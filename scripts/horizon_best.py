"""Build, fit and run per-horizon Kp models (1/3/6/10/24 h).

Stages (run from the project root):
  py -3.13 scripts/horizon_best.py --train-h1
  py -3.13 scripts/horizon_best.py --collect --chunk-size 32 --device auto
  py -3.13 scripts/horizon_best.py --fit
  py -3.13 scripts/horizon_best.py --predict "2024-05-10 18:00"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from swxlib.dataset import load_hourly_frame
from swxlib.forecast_kp import MODEL
from swxlib.horizon_best import (
    HORIZONS,
    NEURAL_MODELS,
    SCHEMA,
    HorizonBestForecaster,
    fit_policy,
)
from swxlib.stacked_ensemble import chronos_many, sha256_file, transformer_many
from swx_transformer.config import Config
from swx_transformer.predict import StormPredictor


def collect(args):
    outdir = Path(args.model_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    config = Config(data_dir=args.data_dir, prediction_horizons=HORIZONS)
    raw = load_hourly_frame(config.years_train + config.years_val + config.years_test, data_dir=args.data_dir, strict=True)
    predictor = StormPredictor(
        Config(data_dir=args.data_dir, prediction_horizons=HORIZONS, device=args.device),
        args.transformer,
    )
    identity = {
        'schema': SCHEMA,
        'transformer_sha256': sha256_file(args.transformer),
        'chronos_model': MODEL,
        'stride_hours': 1,
        'smoke': False,
        'archive_revision_aware': False,
        'chronos_cross_learning': False,
        'horizons': list(HORIZONS),
    }
    for split in ('val', 'test'):
        with np.load(Path(args.lgbm_dir) / f'{split}_predictions.npz', allow_pickle=False) as l2:
            times = pd.DatetimeIndex(l2['issue_time'].astype('datetime64[ns]'))
            l2_horizons = tuple(int(x) for x in l2['horizons'])
            l2_truth = l2['truth'].astype(float)
        if not len(times):
            raise ValueError(f'No LightGBM issue times for {split}')
        truth = np.column_stack([
            raw['kp'].shift(-h).reindex(times).to_numpy(dtype=float)
            for h in HORIZONS
        ])
        if not np.isfinite(truth).all():
            raise ValueError(f'Missing Kp truth on the requested issue grid ({split})')
        for j, h in enumerate(l2_horizons):
            if not np.allclose(truth[:, HORIZONS.index(h)], l2_truth[:, j], rtol=0, atol=1e-6):
                raise ValueError(f'Truth mismatch with LightGBM cache for {h}h ({split})')
        print(f'{split}: {len(times)} issue times (full hourly grid), horizons={HORIZONS}', flush=True)
        tr = transformer_many(raw, times, predictor, horizons=HORIZONS)
        ch = chronos_many(raw, times, horizons=HORIZONS, chunk_size=args.chunk_size, progress=True)
        dest = outdir / f'{split}_neural.npz'
        tmp = outdir / f'{split}_neural.tmp.npz'
        np.savez_compressed(
            tmp,
            issue_time=times.to_numpy(dtype='datetime64[ns]'),
            horizons=np.asarray(HORIZONS),
            models=np.asarray(NEURAL_MODELS),
            truth=truth.astype(np.float32),
            probability=np.stack([tr, ch], axis=2),
            metadata=np.asarray(json.dumps(identity, sort_keys=True)),
        )
        tmp.replace(dest)
        print(f'Saved {dest}', flush=True)


def train_h1(args):
    from swxlib.distributional_lgbm import train_models

    out = Path(args.model_dir) / 'lgbm_h1'
    config = Config(
        data_dir=args.data_dir,
        prediction_horizons=(1,),
        output_dir=str(out),
        smoke=False,
    )
    raw = load_hourly_frame(
        config.years_train + config.years_val + config.years_test,
        data_dir=args.data_dir,
        strict=True,
    )
    print(f'Training dedicated 1h LightGBM/physics/transition models -> {out}', flush=True)
    train_models(config, output_dir=str(out), rounds=args.rounds, threads=args.threads, raw=raw)


def fit(args):
    fit_policy(
        lgbm_dir=args.lgbm_dir,
        neural_dir=args.model_dir,
        h1_dir=str(Path(args.model_dir) / 'lgbm_h1'),
        transformer_path=args.transformer,
        data_dir=args.data_dir,
    )


def predict(args):
    ts = pd.Timestamp(args.predict)
    if ts.tzinfo is not None:
        ts = ts.tz_convert('UTC').tz_localize(None)
    raw = load_hourly_frame(list(range(2014, 2026)), data_dir=args.data_dir, strict=True)
    forecaster = HorizonBestForecaster(
        args.model_dir,
        lgbm_dir=args.lgbm_dir,
        h1_dir=str(Path(args.model_dir) / 'lgbm_h1'),
        transformer_path=args.transformer,
        device=args.device,
    )
    result = forecaster.predict(ts, raw)
    print(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--collect', action='store_true', help='collect full-hourly Transformer/Chronos caches for 1/3/6/10/24h')
    group.add_argument('--train-h1', action='store_true', help='train dedicated 1h LightGBM/physics/transition models')
    group.add_argument('--fit', action='store_true', help='select per-horizon models on validation and write policy.json/metrics.json')
    group.add_argument('--predict', metavar='UTC_TIMESTAMP', help='run strict per-horizon forecast for an archive issue time')
    ap.add_argument('--data-dir', default='data')
    ap.add_argument('--model-dir', default='models/horizon_best_v1')
    ap.add_argument('--lgbm-dir', default='models/lgbm_v2')
    ap.add_argument('--transformer', default='models/transformer_v2/best_model.pt')
    ap.add_argument('--chunk-size', type=int, default=32)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--rounds', type=int, default=240)
    ap.add_argument('--threads', type=int, default=4)
    args = ap.parse_args()
    if args.chunk_size < 1 or args.rounds < 1 or args.threads < 1:
        ap.error('Invalid chunk size, rounds or threads')
    if args.collect:
        collect(args)
    elif args.train_h1:
        train_h1(args)
    elif args.fit:
        fit(args)
    else:
        predict(args)


if __name__ == '__main__':
    main()
