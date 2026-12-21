"""LIVE — «Прогноз на 6 часов»: self-check of the operational package.

Checks:
  1. SHA256 of packaged files against SHA256SUMS.txt (state/ excluded);
  2. required model/data/script/doc/plot/evaluation files are present;
  3. saved LGBM + transformer weights reproduce the packaged ensemble PMFs
     for validation 2023 and retrospective test 2024-2025 from the
     live-compatible data contract (OMNI2 + GFZ);
  4. the packaged formal evaluation JSON matches deterministic recomputation;
  5. live-contract checks:
       - feature causality: perturbing/truncating future rows after issue time
         does not change features at the issue row;
       - replay frame parity: build_live_frame(use_live=False) reproduces
         archived features at a historical issue time;
       - fail-closed live quality: with empty live state, mode=live rejects
         archive-only sources instead of emitting a usable forecast.

Writes ``outputs/verify_report.json`` and exits non-zero on any failure.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import evaluate_model  # noqa: E402
import predict  # noqa: E402
from swxlib.distributional_lgbm import make_features  # noqa: E402
from swxlib.live6h import build_live_frame, issue_quality, prepare_live_data  # noqa: E402
from swxlib.tiered_6h import data_config  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def check_sums() -> dict:
    sums_path = PACKAGE_ROOT / 'SHA256SUMS.txt'
    if not sums_path.exists():
        return {'ok': False, 'error': 'SHA256SUMS.txt not found'}
    checked, failed = 0, []
    for line in sums_path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split('  ', 1)
        path = PACKAGE_ROOT / rel
        if not path.exists():
            failed.append({'path': rel, 'error': 'missing'})
            continue
        actual = sha256(path)
        checked += 1
        if actual != expected:
            failed.append({'path': rel, 'expected': expected, 'actual': actual})
    return {'ok': not failed, 'files_checked': checked, 'failures': failed}


def _metric_close(a, b, tol=1e-12) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= tol
    return a == b


def check_live_contract(config, data: dict, raw: dict) -> dict:
    """Causality, replay parity and fail-closed quality checks."""
    details = {}
    ok = True
    dcfg = data_config(config)
    features = data['features']
    issue = pd.Timestamp('2025-12-31 12:00:00')
    if issue not in features.index:
        return {'ok': False, 'error': 'test issue time missing from features'}
    # 1) Future truncation/perturbation must not change the issue feature row.
    hist = data['raw'].loc[:issue]
    trunc_features = make_features(hist, dcfg)
    full_row = features.loc[issue]
    trunc_row = trunc_features.loc[issue]
    diffs = {}
    for col in features.columns:
        a, b = full_row[col], trunc_row[col]
        if pd.isna(a) and pd.isna(b):
            continue
        if pd.isna(a) != pd.isna(b):
            diffs[col] = [None if pd.isna(a) else float(a), None if pd.isna(b) else float(b)]
        elif abs(float(a) - float(b)) > 1e-9:
            diffs[col] = [float(a), float(b)]
    causality_ok = not diffs
    details['causality'] = {
        'ok': causality_ok,
        'issue_time': issue.isoformat(),
        'columns_checked': len(features.columns),
        'differing_columns': list(diffs)[:10],
    }
    if not causality_ok:
        ok = False

    # 2) Replay frame builder matches archive features at the same issue time.
    frame, meta = build_live_frame(PACKAGE_ROOT / 'data', PACKAGE_ROOT / 'state',
                                   as_of=issue, use_live=False)
    replay_features = make_features(frame, dcfg)
    replay_row = replay_features.loc[issue]
    replay_diffs = {}
    for col in features.columns:
        a, b = full_row[col], replay_row[col]
        if pd.isna(a) and pd.isna(b):
            continue
        if pd.isna(a) != pd.isna(b) or abs(float(a) - float(b)) > 1e-9:
            replay_diffs[col] = [None if pd.isna(a) else float(a),
                                 None if pd.isna(b) else float(b)]
    replay_ok = not replay_diffs
    details['replay_frame_parity'] = {
        'ok': replay_ok,
        'issue_time': issue.isoformat(),
        'sources': {'wind': meta.get('wind_last_utc'), 'mag': meta.get('mag_last_utc')},
        'differing_columns': list(replay_diffs)[:10],
    }
    if not replay_ok:
        ok = False

    # 3) Fail-closed: live mode with empty state must reject archive-only sources.
    with tempfile.TemporaryDirectory() as tmp:
        frame_live, meta_live = build_live_frame(PACKAGE_ROOT / 'data', Path(tmp),
                                                 as_of=issue, use_live=True)
        feats_live = make_features(frame_live, dcfg)
        quality = issue_quality(frame_live, feats_live, issue, config, mode='live', meta=meta_live)
    fail_closed = (quality.get('ok') is False and
                   'live_feed_source_not_fresh' in quality.get('reasons', []))
    details['fail_closed_live'] = {
        'ok': bool(fail_closed),
        'quality_status': quality.get('status'),
        'reasons': quality.get('reasons'),
        'live_sources': quality.get('details', {}).get('latest_sources'),
    }
    if not fail_closed:
        ok = False
    return {'ok': bool(ok), **details}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--skip-sums', action='store_true')
    ap.add_argument('--skip-rebuild', action='store_true')
    ap.add_argument('--skip-eval', action='store_true')
    ap.add_argument('--skip-live', action='store_true')
    ap.add_argument('--out', type=Path, default=PACKAGE_ROOT / 'outputs' / 'verify_report.json')
    args = ap.parse_args()
    started = time.time()
    report = {
        'model_name': predict.MODEL_NAME,
        'package': str(PACKAGE_ROOT),
        'generated_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'checks': {},
        'ok': False,
    }
    failures = []

    if not args.skip_sums:
        sums = check_sums()
        report['checks']['sha256'] = sums
        if not sums['ok']:
            failures.append('sha256')
        print(f"SHA256: {sums.get('files_checked', 0)} files, "
              f"{len(sums.get('failures', []))} failed", flush=True)
    else:
        report['checks']['sha256'] = {'skipped': True}

    required = [
        'model/config.json',
        'model/ensemble_predictions.npz',
        'model/lgbm_training.json',
        'model/transformer_training.json',
        'model/transformer/transformer_seed42.pt',
        'model/event_training.json',
        'model/event_lgbm/ge5/event_ge5_seed42.txt',
        'model/event_lgbm/ge8/event_ge8_seed42.txt',
        'model/feature_order.json',
        'model/data_contract.json',
        'model/training_history.json',
        'data/omni/omni2_2023.dat',
        'data/gfz/Kp_ap_Ap_SN_F107_since_1932.txt',
        'plots/kp_interactive.html',
        'plots/plot_metrics.json',
        'evaluation/candidate_metrics.json',
        'outputs/inference_summary.json',
        'outputs/live_prediction.json',
        'outputs/live_replay_prediction.json',
        'scripts/experiment_live_6h.py',
        'scripts/predict.py',
        'scripts/live_predict.py',
        'scripts/live_refresh.py',
        'scripts/evaluate_model.py',
        'docs/LIVE_CAUSALITY.md',
        'TASK_SPEC_LIVE.md',
        'MODEL_CARD.md',
        'DATA.md',
        'README_LIVE.md',
    ]
    missing = [rel for rel in required if not (PACKAGE_ROOT / rel).exists()]
    report['checks']['required_files'] = {
        'ok': not missing, 'checked': len(required), 'missing': missing}
    if missing:
        failures.append('required_files')
    print(f"Required files: {len(required) - len(missing)}/{len(required)} present",
          flush=True)

    # v2 artifacts: every listed storm-specialist booster and the fitted
    # validation-only tail reconstruction must be present in the package.
    event_path = PACKAGE_ROOT / 'model' / 'event_training.json'
    history_path = PACKAGE_ROOT / 'model' / 'training_history.json'
    event_missing = []
    event_boosters = 0
    tail_present = False
    schema = None
    if event_path.exists() and history_path.exists():
        event_summary = json.loads(event_path.read_text(encoding='utf-8'))
        history_payload = json.loads(history_path.read_text(encoding='utf-8'))
        schema = history_payload.get('schema')
        tail_present = bool(
            history_payload.get('calibration', {}).get('tail_reconstruction', {}).get('stack_models'))
        for threshold, entry in event_summary.get('models', {}).items():
            for item in entry.get('models', []):
                event_boosters += 1
                rel = (f"model/event_lgbm/ge{int(float(threshold))}/"
                       f"{item['file']}")
                if not (PACKAGE_ROOT / rel).exists():
                    event_missing.append(rel)
    else:
        event_missing.extend(['model/event_training.json', 'model/training_history.json'])
    v2_ok = bool(schema == 'tiered_6h_live_v2' and tail_present and
                 not event_missing and event_boosters > 0)
    report['checks']['v2_artifacts'] = {
        'ok': v2_ok,
        'schema': schema,
        'tail_reconstruction_present': tail_present,
        'event_boosters_listed': event_boosters,
        'missing_event_boosters': event_missing,
    }
    if not v2_ok:
        failures.append('v2_artifacts')
    print(f"v2 artifacts: schema={schema}, tail={tail_present}, "
          f"event boosters={event_boosters} -> {'OK' if v2_ok else 'FAIL'}",
          flush=True)

    config = predict.load_config()
    data = None
    if not args.skip_rebuild or not args.skip_live:
        data = prepare_live_data(config)
    if data is not None:
        report['checks']['live_contract'] = data.get('live_contract')

    if not args.skip_rebuild:
        rebuild = {}
        for split in ('val', 'test'):
            rebuilt = predict.rebuild_ensemble(data, config, split, device=args.device)
            metrics = predict.evaluate_rebuilt(split, rebuilt)
            ok = (metrics['times_match_saved'] and
                  metrics['max_abs_truth_diff_vs_saved'] <= 1e-5 and
                  metrics['max_abs_pmf_diff_vs_saved'] <= 5e-4)
            metrics['ok'] = bool(ok)
            rebuild[split] = metrics
            if not ok:
                failures.append(f'rebuild_{split}')
            print(f"Rebuild {split}: max|dPMF|={metrics['max_abs_pmf_diff_vs_saved']:.3e} "
                  f"tier_acc={metrics['tier_accuracy']:.4f} "
                  f"MAE={metrics['kp_mae']:.4f} -> {'OK' if ok else 'FAIL'}", flush=True)
        report['checks']['rebuild_from_weights'] = {'ok': all(v['ok'] for v in rebuild.values()),
                                                    'splits': rebuild}
    else:
        report['checks']['rebuild_from_weights'] = {'skipped': True}

    if not args.skip_eval:
        stored_path = PACKAGE_ROOT / 'evaluation' / 'candidate_metrics.json'
        stored = json.loads(stored_path.read_text(encoding='utf-8'))
        recomputed = evaluate_model.compute_candidate_metrics(
            PACKAGE_ROOT / 'model' / 'ensemble_predictions.npz')
        pairs = []
        for split in ('val', 'test'):
            for key in ('ap', 'auc', 'brier', 'bss'):
                pairs.append((f'{split}.{key}',
                              stored['candidate'][split]['calibrated'][key],
                              recomputed['candidate'][split]['calibrated'][key]))
        for cap in ('0.1', '0.2'):
            for split in ('val', 'test'):
                for key in ('precision', 'recall', 'false_alarms_per_day',
                            'episode_recall', 'episodes_detected', 'episodes'):
                    pairs.append((f'alert_{cap}.{split}.{key}',
                                  stored['candidate']['alerts'][cap][split][key],
                                  recomputed['candidate']['alerts'][cap][split][key]))
            pairs.append((f'alert_{cap}.threshold',
                          stored['candidate']['alerts'][cap]['threshold_fixed_from_validation'],
                          recomputed['candidate']['alerts'][cap]['threshold_fixed_from_validation']))
        mismatches = [
            {'field': name, 'stored': a, 'recomputed': b}
            for name, a, b in pairs if not _metric_close(a, b)
        ]
        for level in ('5', '6', '7', '8'):
            for split in ('val', 'test'):
                for key in ('ap', 'auc', 'bss'):
                    a = stored['severity']['thresholds'][level][f'{split}_calibrated'][key]
                    b = recomputed['severity']['thresholds'][level][f'{split}_calibrated'][key]
                    if not _metric_close(a, b):
                        mismatches.append({'field': f'severity_{level}.{split}.{key}',
                                           'stored': a, 'recomputed': b})
        report['checks']['formal_evaluation'] = {
            'ok': not mismatches,
            'fields_checked': len(pairs) + 4 * 2 * 3,
            'mismatches': mismatches,
            'val_ap': recomputed['candidate']['val']['calibrated']['ap'],
            'test_ap': recomputed['candidate']['test']['calibrated']['ap'],
            'test_bss': recomputed['candidate']['test']['calibrated']['bss'],
        }
        if mismatches:
            failures.append('formal_evaluation')
        print(f"Formal evaluation: {len(pairs) + 24} fields, "
              f"{len(mismatches)} mismatches -> {'OK' if not mismatches else 'FAIL'}",
              flush=True)
    else:
        report['checks']['formal_evaluation'] = {'skipped': True}

    if not args.skip_live:
        live_checks = check_live_contract(config, data, data['raw'])
        report['checks']['live_checks'] = live_checks
        if not live_checks['ok']:
            failures.append('live_checks')
        print(f"Live contract checks: causality={live_checks['causality']['ok']} "
              f"replay_parity={live_checks['replay_frame_parity']['ok']} "
              f"fail_closed={live_checks['fail_closed_live']['ok']} -> "
              f"{'OK' if live_checks['ok'] else 'FAIL'}", flush=True)
        # Check live replay JSON output is sane, if present.
        replay_path = PACKAGE_ROOT / 'outputs' / 'live_replay_prediction.json'
        if replay_path.exists():
            payload = json.loads(replay_path.read_text(encoding='utf-8'))
            pmf = np.asarray(payload.get('probability', {}).get('pmf', []), dtype=float)
            sane = (payload.get('status') == 'ok' and len(pmf) == 28 and
                    abs(float(pmf.sum()) - 1.0) <= 1e-4 and np.isfinite(pmf).all())
            report['checks']['live_replay_output'] = {
                'ok': bool(sane), 'issue_time_utc': payload.get('issue_time_utc'),
                'status': payload.get('status')}
            if not sane:
                failures.append('live_replay_output')
    else:
        report['checks']['live_checks'] = {'skipped': True}

    report['failures'] = failures
    report['ok'] = not failures
    report['elapsed_seconds'] = round(time.time() - started, 2)
    out = args.out if args.out.is_absolute() else PACKAGE_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f"LIVE VERIFY: {'OK' if report['ok'] else 'FAILED'} "
          f"({report['elapsed_seconds']} s); report: {out}", flush=True)
    if not report['ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
