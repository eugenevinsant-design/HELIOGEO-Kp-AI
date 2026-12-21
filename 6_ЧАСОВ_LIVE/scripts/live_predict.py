"""LIVE — «Прогноз на 6 часов»: operational live inference CLI.

Builds a causal hourly frame from the package archive tail + refreshed live
feeds, computes the live-contract features and runs the saved ensemble.  The
output is a full 28-point Kp PMF for the 3-hour target bin containing
``issue_time + 6 h`` plus tier point, quantiles and tail probabilities.

Fail-closed policy (default): if freshness/coverage/source checks fail, the
script writes ``status=stale`` with no probability output and exits with code
2.  Use ``--allow-degraded`` only for diagnostics; results are explicitly
marked stale and must not be treated as operational forecasts.

Examples:
    python scripts\\live_refresh.py
    python scripts\\live_predict.py --as-of 2026-12-20T02:00:00Z
    python scripts\\live_predict.py --mode replay --as-of 2025-06-15T12:00:00Z
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from swxlib.distributional_lgbm import make_features  # noqa: E402
from swxlib.live6h import (  # noqa: E402
    build_live_frame,
    issue_quality,
    refresh_live_state,
)
from swxlib.point_decision import optimal_point  # noqa: E402
from swxlib.probability import normalize_mass  # noqa: E402
from swxlib.tiered_6h import (  # noqa: E402
    KP_GRID,
    SCHEMA,
    TieredConfig,
    data_config,
    tier_point,
)
import predict as infer  # noqa: E402

MODEL_NAME = infer.MODEL_NAME
MODEL_DIR = PACKAGE_ROOT / 'model'
DATA_DIR = PACKAGE_ROOT / 'data'
STATE_DIR = PACKAGE_ROOT / 'state'


def _atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
                   encoding='utf-8')
    tmp.replace(path)


def _parse_issue_time(value: str | None) -> pd.Timestamp:
    if value is None:
        return pd.Timestamp.now(tz='UTC').floor('h').tz_localize(None)
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert('UTC').tz_localize(None)
    return ts.floor('h')


def _load_alert_config(model_dir: Path) -> dict | None:
    """Read validation-only Platt calibrator/threshold for tail alerts if evaluated."""
    path = PACKAGE_ROOT / 'evaluation' / 'candidate_metrics.json'
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
        candidate = payload['candidate']
        calibration = candidate['calibration']['model']
        alerts = {}
        for cap, entry in candidate.get('alerts', {}).items():
            alerts[cap] = float(entry['threshold_fixed_from_validation'])
        return {'calibrator': calibration, 'thresholds': alerts,
                'fit_split': candidate['calibration'].get('fit_split')}
    except Exception:
        return None


def _probability_fields(pmf: np.ndarray) -> dict:
    pmf = normalize_mass(np.asarray(pmf, dtype=float).reshape(28))
    order = np.argsort(-pmf)
    expected = float(pmf @ KP_GRID)
    tier_kp = float(tier_point(pmf[None, :])[0])
    optimal_kp, _ = optimal_point(pmf[None, :])
    cdf = np.cumsum(pmf)
    q10 = float(KP_GRID[min(27, int((cdf < 0.10).sum()))])
    q90 = float(KP_GRID[min(27, int((cdf < 0.90).sum()))])
    return {
        'pmf_kp_grid': [round(float(x), 6) for x in KP_GRID],
        'pmf': [round(float(x), 8) for x in pmf],
        'expected_kp': round(expected, 4),
        'tier_point_kp': round(tier_kp, 4),
        'optimal_point_kp': round(float(np.asarray(optimal_kp).reshape(-1)[0]), 4),
        'map_kp': round(float(KP_GRID[int(order[0])]), 4),
        'q10_kp': round(q10, 4),
        'q90_kp': round(q90, 4),
        'p_kp_ge_5': round(float(pmf[15:].sum()), 6),
        'p_kp_ge_6': round(float(pmf[18:].sum()), 6),
        'p_kp_ge_7': round(float(pmf[21:].sum()), 6),
        'p_kp_ge_8': round(float(pmf[24:].sum()), 6),
    }


def _alerts(pmf: np.ndarray, alert_cfg: dict | None) -> dict | None:
    if not alert_cfg:
        return None
    try:
        import evaluate_final as ef  # local import
        raw = ef.tail_probability(np.asarray(pmf, dtype=float).reshape(1, 28), ef.STORM_THRESHOLD)
        calibrated = ef.apply_calibrator(raw, alert_cfg['calibrator'])
        out = {
            'storm_threshold_kp': ef.STORM_THRESHOLD,
            'raw_tail_probability': round(float(raw[0]), 6),
            'calibrated_tail_probability': round(float(calibrated[0]), 6),
            'fit_split': alert_cfg.get('fit_split'),
            'thresholds': {},
        }
        for cap, threshold in alert_cfg['thresholds'].items():
            out['thresholds'][cap] = {
                'threshold': threshold,
                'alert': bool(float(calibrated[0]) >= threshold),
            }
        return out
    except Exception as exc:
        return {'error': f'{type(exc).__name__}: {exc}'}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--as-of', default=None,
                    help='Issue time UTC ISO (default: current UTC floored hour)')
    ap.add_argument('--mode', choices=('live', 'replay'), default='live')
    ap.add_argument('--data-dir', type=Path, default=DATA_DIR)
    ap.add_argument('--state-dir', type=Path, default=STATE_DIR)
    ap.add_argument('--model-dir', type=Path, default=MODEL_DIR)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--out', type=Path, default=PACKAGE_ROOT / 'outputs' / 'live_prediction.json')
    ap.add_argument('--refresh', action='store_true',
                    help='Refresh live feeds before inference (live mode only)')
    ap.add_argument('--allow-degraded', action='store_true',
                    help='Emit probabilities marked stale even when quality checks fail')
    args = ap.parse_args()

    data_dir = args.data_dir if args.data_dir.is_absolute() else PACKAGE_ROOT / args.data_dir
    state_dir = args.state_dir if args.state_dir.is_absolute() else PACKAGE_ROOT / args.state_dir
    model_dir = args.model_dir if args.model_dir.is_absolute() else PACKAGE_ROOT / args.model_dir
    out_path = args.out if args.out.is_absolute() else PACKAGE_ROOT / args.out
    issue_time = _parse_issue_time(args.as_of)
    use_live = args.mode == 'live'
    refresh_report = None
    if args.refresh:
        if not use_live:
            ap.error('--refresh is only valid in live mode')
        refresh_report = refresh_live_state(data_dir, state_dir)

    config = infer.load_config(data_dir, model_dir=model_dir)
    frame, meta = build_live_frame(data_dir, state_dir, as_of=issue_time,
                                   use_live=use_live)
    dcfg = data_config(config)
    features = make_features(frame, dcfg)
    quality = issue_quality(frame, features, issue_time, config, mode=args.mode, meta=meta)
    payload = {
        'model_name': MODEL_NAME,
        'schema': SCHEMA,
        'generated_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'mode': args.mode,
        'issue_time_utc': issue_time.isoformat() + 'Z',
        'target_bin_utc': (issue_time + pd.Timedelta(hours=config.horizon)).floor('3h').isoformat() + 'Z',
        'horizon_hours': int(config.horizon),
        'status': 'ok' if quality['ok'] else 'stale',
        'ok': bool(quality['ok']),
        'quality': quality,
        'feeds': meta,
        'refresh': refresh_report,
    }
    if not quality['ok'] and not args.allow_degraded:
        payload['message'] = ('Fail-closed: live data are missing/stale/insufficient; '
                              'no probability output emitted. Use --allow-degraded only for diagnostics.')
        _atomic_json(out_path, payload)
        print(f"STALE {issue_time.isoformat()}Z: {', '.join(quality['reasons'])}; "
              f"report: {out_path}", file=sys.stderr)
        raise SystemExit(2)

    pos = int(features.index.get_loc(issue_time))
    if pos < int(config.context_length) - 1:
        payload['status'] = 'stale'
        payload['ok'] = False
        payload['message'] = 'Insufficient context for inference'
        _atomic_json(out_path, payload)
        print('STALE: insufficient context for inference', file=sys.stderr)
        raise SystemExit(2)
    feature_order = infer.load_feature_order(model_dir)
    result = infer.predict_calibrated_pmf(
        features, np.asarray([pos], dtype=int), config,
        device=args.device, model_dir=model_dir, feature_order=feature_order)
    pmf = result['pmf'][0]
    payload['probability'] = _probability_fields(pmf)
    alerts = _alerts(pmf, _load_alert_config(model_dir))
    if alerts is not None:
        payload['alerts'] = alerts
    payload['calibration'] = {
        'temperatures': result['temperatures'],
        'blend_weights': result['blend_weights'],
        'tail_blend_alpha': result.get('tail_blend_alpha'),
    }
    if not quality['ok']:
        payload['message'] = 'DEGRADED diagnostic output only; data quality checks failed.'
    _atomic_json(out_path, payload)
    state_latest = state_dir / 'live' / 'latest_prediction.json'
    _atomic_json(state_latest, payload)
    print(f"{payload['status'].upper()} {issue_time.isoformat()}Z -> "
          f"tier_point={payload['probability']['tier_point_kp']:.2f} "
          f"E[Kp]={payload['probability']['expected_kp']:.2f} "
          f"P(Kp>=5)={payload['probability']['p_kp_ge_5']:.3f}; report: {out_path}",
          flush=True)


if __name__ == '__main__':
    main()
