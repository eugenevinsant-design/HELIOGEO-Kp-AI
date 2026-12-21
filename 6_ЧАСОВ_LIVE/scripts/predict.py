"""LIVE — «Прогноз на 6 часов»: archive replay / ensemble reconstruction.

Loads the freshly trained LightGBM boosters and transformer checkpoints from
the package-local ``model/`` directory, rebuilds the live-compatible causal
features (OMNI2 solar wind/IMF/Dst + GFZ Kp/SN/F10.7) from the package archive
and reproduces the saved ensemble PMFs for validation 2023 and retrospective
test 2024-2025.

Historical truth/features are live-compatible: the source contract matches
operational operation, while operational snapshots are handled separately by
``scripts/live_predict.py``.  This script never refits or overwrites weights.

Example (from package root):
    python scripts\\predict.py --split all --save-csv
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import expit, logit
import torch

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from swxlib.live6h import prepare_live_data  # noqa: E402
from swxlib.point_decision import optimal_point  # noqa: E402
from swxlib.probability import apply_temperature, normalize_mass  # noqa: E402
from swxlib.tiered_6h import (  # noqa: E402
    EVENT_THRESHOLDS,
    HORIZON,
    KP_GRID,
    TieredConfig,
    TieredTransformer,
    data_config,
    predict_lgbm_probability,
    reconstruct_pmf_from_tails,
    tail_probability_rows,
    tier_metrics,
    tier_point,
)
from swx_transformer.data import FeatureScaler  # noqa: E402

MODEL_NAME = 'LIVE — Прогноз на 6 часов'
MODEL_DIR = PACKAGE_ROOT / 'model'
DATA_DIR = PACKAGE_ROOT / 'data'


def _resolve_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if str(name).startswith('cuda') and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def load_config(data_dir: Path | None = None, model_dir: Path = MODEL_DIR) -> TieredConfig:
    """Load the trained model configuration, pointing data at this package."""
    payload = json.loads((Path(model_dir) / 'config.json').read_text(encoding='utf-8'))
    payload['data_dir'] = str((data_dir or DATA_DIR).resolve())
    payload['output_dir'] = str(Path(model_dir).resolve())
    return TieredConfig(**payload)


def load_bundle(split: str, model_dir: Path = MODEL_DIR) -> dict:
    """Load the saved ensemble reference bundle for a split."""
    with np.load(Path(model_dir) / 'ensemble_predictions.npz', allow_pickle=False) as z:
        times = pd.DatetimeIndex(z[f'{split}_issue_time'].astype('datetime64[ns]'))
        truth = z[f'{split}_truth'].astype(float)
        pmf = normalize_mass(z[f'{split}_probability'].astype(float))
    return {'times': times, 'truth': truth, 'pmf': pmf}


@torch.no_grad()
def _predict_transformers(features: pd.DataFrame, issue_positions: np.ndarray,
                          config: TieredConfig, device: torch.device,
                          batch_size: int = 128, model_dir: Path = MODEL_DIR) -> np.ndarray:
    """Average the saved transformer seeds into one PMF per issue row."""
    model_dir = Path(model_dir)
    transformer_summary = json.loads(
        (model_dir / 'transformer_training.json').read_text(encoding='utf-8'))
    context_len = int(config.context_length)
    model_files = sorted((model_dir / 'transformer').glob('transformer_seed*.pt'))
    if not model_files:
        raise FileNotFoundError('No transformer checkpoints in model/transformer')
    models_by_file = {m['file']: m for m in transformer_summary.get('models', [])}
    ordered = []
    for info in transformer_summary.get('models', []):
        path = model_dir / 'transformer' / info['file']
        if path.exists():
            ordered.append((path, info))
    for path in model_files:
        if not any(path == p for p, _ in ordered):
            ordered.append((path, models_by_file.get(path.name, {'seed': path.stem})))
    if not ordered:
        raise FileNotFoundError('No transformer checkpoints listed in training JSON')

    seed_probs = []
    for path, info in ordered:
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        cfg_dict = dict(ckpt['config'])
        cfg_dict['output_dir'] = str(model_dir)
        ckpt_cfg = TieredConfig(**cfg_dict)
        model = TieredTransformer(ckpt_cfg, int(ckpt['n_features']))
        model.load_state_dict(ckpt['model_state'])
        model.to(device)
        model.eval()
        scaler = FeatureScaler.from_state_dict(ckpt['scaler'])
        values = scaler.transform(features)
        probs = np.empty((len(issue_positions), 28), dtype=np.float64)
        for start in range(0, len(issue_positions), batch_size):
            batch_pos = issue_positions[start:start + batch_size]
            contexts = np.stack([
                values[int(pos) - context_len + 1:int(pos) + 1]
                for pos in batch_pos
            ], axis=0).astype(np.float32)
            logits = model(torch.from_numpy(contexts).to(device))['logits'].float()
            probs[start:start + len(batch_pos)] = (
                torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64))
        seed_probs.append(normalize_mass(probs))
        print(f"  transformer seed {info.get('seed', '?')}: {path.name} "
              f"({len(issue_positions)} rows)", flush=True)
    return normalize_mass(np.mean(np.stack(seed_probs, axis=0), axis=0))


def _lgbm_feature_order(data: dict) -> list[str]:
    """Exact training column order used when the boosters were fitted."""
    train_frame = data['parts']['train'][0]
    return [str(c) for c in train_frame.columns if train_frame[c].notna().any()]


def load_feature_order(model_dir: Path = MODEL_DIR, data: dict | None = None) -> list[str]:
    """Return saved booster feature order, falling back to training data."""
    model_dir = Path(model_dir)
    for name in ('feature_order.json', 'data_contract.json'):
        path = model_dir / name
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding='utf-8'))
        order = payload.get('feature_order') or payload.get('feature_order_names')
        if not order and name == 'data_contract.json':
            order = None
        if order:
            return [str(c) for c in order]
    if data is not None:
        return _lgbm_feature_order(data)
    raise FileNotFoundError(f'No saved LGBM feature order in {model_dir}')


def _predict_lgbm_candidate(objective: str, features: pd.DataFrame,
                            issue_positions: np.ndarray,
                            feature_order: list[str] | None = None,
                            model_dir: Path = MODEL_DIR,
                            lgbm_summary: dict | None = None) -> np.ndarray:
    """Average the saved LightGBM booster seeds for one objective."""
    import lightgbm as lgb
    model_dir = Path(model_dir)
    if lgbm_summary is None:
        lgbm_summary = json.loads(
            (model_dir / 'lgbm_training.json').read_text(encoding='utf-8'))
    entry = lgbm_summary['candidates'][objective]
    rows = features.iloc[issue_positions]
    seed_probs = []
    for item in entry['models']:
        path = model_dir / 'lgbm' / objective / item['file']
        booster = lgb.Booster(model_file=str(path))
        saved_names = list(booster.feature_name())
        generic = all(str(c).startswith('Column_') for c in saved_names)
        if generic:
            if feature_order is None:
                raise ValueError(f'{path.name} has generic feature names and no feature_order was given')
            cols = list(feature_order)
        else:
            cols = saved_names
        if len(cols) != booster.num_feature():
            raise ValueError(f'{path.name}: expected {booster.num_feature()} features, got {len(cols)}')
        missing = [c for c in cols if c not in rows.columns]
        if missing:
            raise ValueError(f'Missing features for {path.name}: {missing[:5]}')
        matrix = rows[cols].to_numpy(dtype=np.float32)
        seed_probs.append(predict_lgbm_probability(booster, matrix, objective))
        print(f"  lgbm {objective} seed {item.get('seed', '?')}: {path.name} "
              f"({len(issue_positions)} rows)", flush=True)
    return normalize_mass(np.mean(np.stack(seed_probs, axis=0), axis=0))


def _predict_event_candidate(threshold: float, features: pd.DataFrame,
                             issue_positions: np.ndarray,
                             feature_order: list[str] | None = None,
                             model_dir: Path = MODEL_DIR,
                             event_summary: dict | None = None) -> np.ndarray:
    """Average the saved binary LightGBM seeds for one storm threshold."""
    import lightgbm as lgb
    model_dir = Path(model_dir)
    if event_summary is None:
        event_summary = json.loads(
            (model_dir / 'event_training.json').read_text(encoding='utf-8'))
    entry = event_summary['models'][str(int(threshold))]
    rows = features.iloc[issue_positions]
    seed_probs = []
    for item in entry['models']:
        path = model_dir / 'event_lgbm' / f'ge{int(threshold)}' / item['file']
        booster = lgb.Booster(model_file=str(path))
        saved_names = list(booster.feature_name())
        generic = all(str(c).startswith('Column_') for c in saved_names)
        if generic:
            if feature_order is None:
                raise ValueError(f'{path.name} has generic feature names and no feature_order was given')
            cols = list(feature_order)
        else:
            cols = saved_names
        if len(cols) != booster.num_feature():
            raise ValueError(f'{path.name}: expected {booster.num_feature()} features, got {len(cols)}')
        missing = [c for c in cols if c not in rows.columns]
        if missing:
            raise ValueError(f'Missing features for {path.name}: {missing[:5]}')
        matrix = rows[cols].to_numpy(dtype=np.float32)
        seed_probs.append(np.asarray(booster.predict(matrix), dtype=float).reshape(-1))
    if not seed_probs:
        raise ValueError(f'No saved event specialist seeds for Kp>={int(threshold)}')
    return np.mean(np.stack(seed_probs, axis=0), axis=0)


def _clip_prob(p):
    return np.clip(np.asarray(p, dtype=float), 1e-5, 1.0 - 1e-5)


def _logit_prob(p):
    return logit(_clip_prob(p))


def predict_calibrated_pmf(features: pd.DataFrame, issue_positions: np.ndarray,
                           config: TieredConfig, *,
                           device: str | torch.device = 'auto',
                           model_dir: Path = MODEL_DIR,
                           feature_order: list[str] | None = None,
                           verbose: bool = False) -> dict:
    """Run saved weights and calibration for arbitrary causal feature rows."""
    model_dir = Path(model_dir)
    device = _resolve_device(device) if isinstance(device, str) else device
    history = json.loads(
        (model_dir / 'training_history.json').read_text(encoding='utf-8'))
    calibration = history['calibration']
    temperatures = {k: float(v['temperature'])
                    for k, v in calibration['temperatures'].items()}
    blend_weights = {k: float(v) for k, v in calibration['blend_weights'].items()}
    lgbm_summary = json.loads(
        (model_dir / 'lgbm_training.json').read_text(encoding='utf-8'))
    if feature_order is None:
        feature_order = load_feature_order(model_dir)
    components: dict[str, np.ndarray] = {}
    for name, weight in blend_weights.items():
        if weight <= 0.0:
            continue
        if name.startswith('lgbm_'):
            objective = name[len('lgbm_'):]
            if objective not in lgbm_summary['candidates']:
                raise ValueError(f'Unknown LGBM component: {name}')
            components[name] = _predict_lgbm_candidate(
                objective, features, issue_positions,
                feature_order=feature_order, model_dir=model_dir,
                lgbm_summary=lgbm_summary)
        elif name == 'transformer':
            components[name] = _predict_transformers(
                features, issue_positions, config, device, model_dir=model_dir)
        else:
            raise ValueError(f'Unknown ensemble component: {name}')
    mixed = np.zeros((len(issue_positions), 28), dtype=np.float64)
    calibrated = {}
    for name, weight in blend_weights.items():
        if weight <= 0.0:
            continue
        cal = apply_temperature(components[name], temperatures[name])
        calibrated[name] = cal
        mixed += weight * cal
    base_ensemble = normalize_mass(mixed)
    result = {
        'pmf': base_ensemble,
        'base_pmf': base_ensemble,
        'components': components,
        'calibrated_components': calibrated,
        'temperatures': temperatures,
        'blend_weights': blend_weights,
    }
    tail_cfg = calibration.get('tail_reconstruction')
    if tail_cfg:
        thresholds = [float(x) for x in tail_cfg.get('thresholds', EVENT_THRESHOLDS)]
        alpha = float(tail_cfg.get('tail_blend_alpha', 0.0))
        event_probs = {}
        if alpha > 0.0 or any(
                tail_cfg.get('stack_models', {}).get(str(int(t)), {}).get('kind') == 'logit_stack'
                for t in thresholds):
            event_summary = json.loads(
                (model_dir / 'event_training.json').read_text(encoding='utf-8'))
            for threshold in thresholds:
                event_probs[threshold] = _predict_event_candidate(
                    threshold, features, issue_positions,
                    feature_order=feature_order, model_dir=model_dir,
                    event_summary=event_summary)
        stack_models = tail_cfg.get('stack_models', {})
        q = np.zeros((len(issue_positions), len(thresholds)), dtype=float)
        for j, threshold in enumerate(thresholds):
            base_tail = tail_probability_rows(base_ensemble, threshold)
            stack = stack_models.get(str(int(threshold)), {})
            if stack.get('kind') == 'logit_stack':
                ev = event_probs[threshold]
                coef = np.asarray(stack['coef'], dtype=float)
                x = np.column_stack([_logit_prob(base_tail), _logit_prob(ev)])
                q[:, j] = expit(float(stack['intercept']) + x @ coef)
            else:
                q[:, j] = base_tail
        reconstructed = reconstruct_pmf_from_tails(base_ensemble, q)
        final_pmf = normalize_mass((1.0 - alpha) * base_ensemble + alpha * reconstructed)
        result.update({
            'pmf': final_pmf,
            'tail_reconstructed_pmf': reconstructed,
            'event_probabilities': event_probs,
            'tail_probabilities': q,
            'tail_blend_alpha': alpha,
            'tail_thresholds': thresholds,
        })
    return result


def rebuild_ensemble(data: dict, config: TieredConfig, split: str,
                     device: str | torch.device = 'auto',
                     model_dir: Path = MODEL_DIR) -> dict:
    """Rebuild the calibrated ensemble PMF from saved weights for a split."""
    if split not in ('val', 'test'):
        raise ValueError('split must be val or test')
    dataset = data['datasets'][split]
    issue_positions = np.asarray(dataset.issue_positions, dtype=int)
    raw = data['raw']
    times = pd.DatetimeIndex(raw.index[issue_positions])
    target = raw['kp'].where(raw['kp'].between(0.0, 9.0)).shift(-config.horizon)
    truth = target.iloc[issue_positions].to_numpy(dtype=np.float64)
    result = predict_calibrated_pmf(
        data['features'], issue_positions, config,
        device=device, model_dir=model_dir,
        feature_order=_lgbm_feature_order(data), verbose=False)
    return {'times': times, 'truth': truth, 'pmf': result['pmf']}


def predictions_frame(issue_times, truth, pmf, *, horizon_hours: int = HORIZON) -> pd.DataFrame:
    """Human-readable per-issue-row prediction table."""
    pmf = normalize_mass(pmf)
    idx = pd.DatetimeIndex(issue_times)
    target_bin = (idx + pd.Timedelta(hours=int(horizon_hours))).floor('3h')
    order = np.argsort(-pmf, axis=1)
    expected = pmf @ KP_GRID
    tier_kp = tier_point(pmf)
    standard_kp, _ = optimal_point(pmf)
    cdf = np.cumsum(pmf, axis=1)
    q10 = KP_GRID[np.minimum(27, (cdf < 0.10).sum(axis=1))]
    q90 = KP_GRID[np.minimum(27, (cdf < 0.90).sum(axis=1))]
    return pd.DataFrame({
        'issue_time_utc': [pd.Timestamp(t).strftime('%Y-%m-%d %H:%M') for t in idx],
        'target_bin_utc': [pd.Timestamp(t).strftime('%Y-%m-%d %H:%M') for t in target_bin],
        'truth_kp': np.round(np.asarray(truth, dtype=float), 4),
        'expected_kp': np.round(expected, 4),
        'tier_point_kp': np.round(tier_kp, 4),
        'optimal_point_kp': np.round(standard_kp, 4),
        'q10_kp': np.round(q10, 4),
        'q90_kp': np.round(q90, 4),
        'p_kp_ge_5': np.round(pmf[:, 15:].sum(axis=1), 6),
        'p_kp_ge_6': np.round(pmf[:, 18:].sum(axis=1), 6),
        'p_kp_ge_7': np.round(pmf[:, 21:].sum(axis=1), 6),
        'p_kp_ge_8': np.round(pmf[:, 24:].sum(axis=1), 6),
        'map_kp': np.round(KP_GRID[order[:, 0]], 4),
    })


def evaluate_rebuilt(split: str, rebuilt: dict, model_dir: Path = MODEL_DIR) -> dict:
    """Compare rebuilt PMFs with the saved reference bundle and summarise."""
    reference = load_bundle(split, model_dir=model_dir)
    same_times = bool(rebuilt['times'].equals(reference['times']))
    truth_diff = float(np.max(np.abs(rebuilt['truth'] - reference['truth']))) \
        if len(reference['truth']) else 0.0
    pmf_diff = float(np.max(np.abs(rebuilt['pmf'] - reference['pmf']))) \
        if len(reference['pmf']) else 0.0
    point = tier_point(rebuilt['pmf'])
    m = tier_metrics(point, rebuilt['truth'])
    rows = len(rebuilt['truth'])
    positives = int((rebuilt['truth'] >= 5.0).sum())
    return {
        'rows_hourly': int(rows),
        'storm_rows_hourly': positives,
        'times_match_saved': same_times,
        'max_abs_truth_diff_vs_saved': truth_diff,
        'max_abs_pmf_diff_vs_saved': pmf_diff,
        'tier_accuracy': float(m['tier_accuracy']),
        'tier_weighted_mae': float(m['tier_weighted_mae']),
        'kp_mae': float(m['kp_mae']),
        'kp_rmse': float(m['kp_rmse']),
        'kp_accuracy_0_5': float(m['kp_accuracy_0_5']),
        'storm_mean_truth': float(rebuilt['truth'][rebuilt['truth'] >= 5].mean())
        if positives else None,
        'storm_mean_tier_point': float(point[rebuilt['truth'] >= 5].mean())
        if positives else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--split', choices=('val', 'test', 'all'), default='all')
    ap.add_argument('--data-dir', type=Path, default=DATA_DIR)
    ap.add_argument('--model-dir', type=Path, default=MODEL_DIR)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--output-dir', type=Path, default=PACKAGE_ROOT / 'outputs')
    ap.add_argument('--save-csv', action='store_true',
                    help='Save per-hourly-row predictions CSV in outputs/')
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args()

    started = time.time()
    data_dir = args.data_dir if args.data_dir.is_absolute() else PACKAGE_ROOT / args.data_dir
    model_dir = args.model_dir if args.model_dir.is_absolute() else PACKAGE_ROOT / args.model_dir
    outdir = args.output_dir if args.output_dir.is_absolute() else PACKAGE_ROOT / args.output_dir
    outdir.mkdir(parents=True, exist_ok=True)
    config = load_config(data_dir, model_dir=model_dir)
    print(f'Model: {MODEL_NAME}; package: {PACKAGE_ROOT}', flush=True)
    print('Preparing live-compatible causal features (OMNI2 + GFZ, 1995-2025)...', flush=True)
    data = prepare_live_data(config)
    splits = ('val', 'test') if args.split == 'all' else (args.split,)
    summary = {
        'model_name': MODEL_NAME,
        'package': str(PACKAGE_ROOT),
        'generated_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'live_contract': data.get('live_contract'),
        'config': {
            'years_train': [min(config.years_train), max(config.years_train)],
            'years_val': config.years_val,
            'years_test': config.years_test,
            'horizon_hours': config.horizon,
            'observation_lag_hours': config.observation_lag_hours,
            'kp_publication_delay_hours': config.kp_publication_delay_hours,
            'issue_phase_features': config.issue_phase_features,
            'context_length': config.context_length,
        },
        'splits': {},
    }
    for split in splits:
        print(f'Rebuilding {split} predictions from saved weights...', flush=True)
        rebuilt = rebuild_ensemble(data, config, split, device=args.device, model_dir=model_dir)
        split_summary = evaluate_rebuilt(split, rebuilt, model_dir=model_dir)
        summary['splits'][split] = split_summary
        if args.save_csv:
            frame = predictions_frame(rebuilt['times'], rebuilt['truth'], rebuilt['pmf'])
            csv_path = outdir / f'predictions_{split}.csv'
            frame.to_csv(csv_path, index=False, encoding='utf-8')
            split_summary['csv'] = str(csv_path.relative_to(PACKAGE_ROOT)) \
                if csv_path.is_relative_to(PACKAGE_ROOT) else str(csv_path)
        if not args.quiet:
            print(f"  {split}: rows={split_summary['rows_hourly']} "
                  f"max|dPMF|={split_summary['max_abs_pmf_diff_vs_saved']:.3e} "
                  f"tier_acc={split_summary['tier_accuracy']:.4f} "
                  f"MAE={split_summary['kp_mae']:.4f}", flush=True)
    summary['elapsed_seconds'] = round(time.time() - started, 2)
    summary_path = outdir / 'inference_summary.json'
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                            encoding='utf-8')
    print(f'Saved {summary_path}', flush=True)


if __name__ == '__main__':
    main()
