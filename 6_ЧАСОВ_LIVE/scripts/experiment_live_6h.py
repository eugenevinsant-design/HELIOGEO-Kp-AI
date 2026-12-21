"""LIVE — «Прогноз на 6 часов»: reproducible training entry point.

Trains the operational live-contract model from package-local data:
  * OMNI2 hourly archive for solar wind / IMF / Dst (1995-2025);
  * GFZ daily file for 3-hour Kp truth/feature and daily SN/F10.7.
Train 1995-2022, validation 2023 only for selection/calibration/thresholds/
early stopping, retrospective test 2024-2025.  Output goes to model/ by
default; existing frozen FINISH packages are never touched.

Example (from package root):
  python scripts\\experiment_live_6h.py --stage all --device auto
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
PACKAGE_ROOT = ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))
DEFAULT_DATA = ROOT / 'data'
DEFAULT_OUTPUT = ROOT / 'model'

from swxlib.tiered_6h import SCHEMA, TieredConfig
from swxlib.live6h import prepare_live_data
from tiered_6h import _atomic_json, run_assemble, run_events, run_lgbm, run_transformer


def build_config(args) -> TieredConfig:
    train_years = list(range(args.train_start, 2023))
    return TieredConfig(
        data_dir=args.data_dir,
        years_train=train_years,
        years_val=[2023],
        years_test=[2024, 2025],
        issue_phase_features=bool(args.issue_phase_features),
        threads=args.threads,
        device=args.device,
        output_dir=args.output_dir,
        epochs=args.epochs if args.epochs is not None else 8,
        patience=args.patience,
        dropout=args.dropout,
        input_dropout=args.input_dropout,
        input_noise=args.input_noise,
        label_smoothing=args.label_smoothing,
        weight_decay=args.weight_decay,
        lgbm_rounds=args.lgbm_rounds if args.lgbm_rounds is not None else 320,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=('lgbm', 'transformer', 'events', 'assemble', 'all'), default='all')
    ap.add_argument('--train-start', type=int, default=1995)
    ap.add_argument('--data-dir', default=str(DEFAULT_DATA))
    ap.add_argument('--output-dir', default=str(DEFAULT_OUTPUT))
    ap.add_argument('--threads', type=int, default=10)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--patience', type=int, default=3)
    ap.add_argument('--dropout', type=float, default=0.30)
    ap.add_argument('--input-dropout', type=float, default=0.10)
    ap.add_argument('--input-noise', type=float, default=0.05)
    ap.add_argument('--label-smoothing', type=float, default=0.05)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--issue-phase-features', action=argparse.BooleanOptionalAction,
                    default=True,
                    help='Causal issue-phase/UTC-hour features (default: on)')
    ap.add_argument('--only-seeds', type=int, nargs='+', default=None)
    ap.add_argument('--lgbm-rounds', type=int, default=None)
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()

    outdir = Path(args.output_dir)
    saved_config = outdir / 'config.json'
    if args.stage == 'assemble' and saved_config.exists():
        payload = json.loads(saved_config.read_text(encoding='utf-8'))
        payload['output_dir'] = str(outdir)
        payload['device'] = args.device
        payload['threads'] = args.threads
        config = TieredConfig(**payload)
    else:
        config = build_config(args)

    print(f'stage={args.stage} output={outdir} train={min(config.years_train)}-{max(config.years_train)} '
          f'val={config.years_val} test={config.years_test} device={config.device} '
          f'threads={config.threads}', flush=True)
    if args.stage == 'assemble':
        run_assemble(config, outdir)
        return

    outdir.mkdir(parents=True, exist_ok=True)
    _atomic_json(outdir / 'config.json', asdict(config))
    started = time.time()
    data = prepare_live_data(config)
    print(f"Prepared live-compatible data in {time.time() - started:.1f}s: rows="
          f"{ {k: len(v[0]) for k, v in data['parts'].items()} } "
          f"features={data['parts']['train'][0].shape[1]}", flush=True)
    contract = {
        'schema': SCHEMA,
        'live_contract': data['live_contract'],
        'raw_columns': [str(c) for c in data['raw'].columns],
        'feature_columns': [str(c) for c in data['features'].columns],
        'feature_order': [str(c) for c in data['parts']['train'][0].columns
                          if data['parts']['train'][0][c].notna().any()],
        'n_features': int(data['features'].shape[1]),
        'rows': {k: int(len(v[0])) for k, v in data['parts'].items()},
        'years_train': config.years_train,
        'years_val': config.years_val,
        'years_test': config.years_test,
        'observation_lag_hours': config.observation_lag_hours,
        'kp_publication_delay_hours': config.kp_publication_delay_hours,
        'issue_phase_features': config.issue_phase_features,
        'context_length': config.context_length,
        'horizon_hours': config.horizon,
    }
    _atomic_json(outdir / 'data_contract.json', contract)
    _atomic_json(outdir / 'feature_order.json', {
        'feature_order': contract['feature_order'],
        'n_features': len(contract['feature_order']),
        'schema': contract['schema'],
    })
    if args.stage in ('lgbm', 'all'):
        run_lgbm(config, data, outdir)
    if args.stage in ('transformer', 'all'):
        run_transformer(config, data, outdir, resume=args.resume, only_seeds=args.only_seeds)
    if args.stage in ('events', 'all'):
        run_events(config, data, outdir)
    if args.stage == 'all':
        run_assemble(config, outdir)


if __name__ == '__main__':
    main()
