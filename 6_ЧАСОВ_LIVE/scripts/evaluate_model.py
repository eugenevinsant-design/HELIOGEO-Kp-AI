"""LIVE — «Прогноз на 6 часов»: formal TASK_SPEC evaluation.

Uses the package's saved ``model/ensemble_predictions.npz`` and the exact
formal protocol from TASK_SPEC.md / evaluate_final.py:
  * target-bin dedup by maximum score over hourly issue rows per target bin;
  * natural validation 2023 for Platt calibration and alert thresholds;
  * validation-fixed thresholds transferred unchanged to retrospective test
    2024-2025;
  * severity G1+/G2+/G3+/G4+ with small-sample flags;
  * episode-cluster bootstrap (500 replicates, seed 42).

The calibration and thresholds are fitted on validation 2023 only; test
2024-2025 is retrospective and is not used for selection.

Example (from package root):
    python scripts\\evaluate_model.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

import evaluate_final as ef  # noqa: E402


def compute_candidate_metrics(bundle_path: Path,
                              *, fp_day_caps=(0.1, 0.2),
                              n_boot: int = 500, seed: int = 42) -> dict:
    """Compute the full candidate evaluation result for a prediction bundle."""
    with np.load(bundle_path, allow_pickle=False) as z:
        val_times = pd.DatetimeIndex(z['val_issue_time'].astype('datetime64[ns]'))
        val_truth = z['val_truth'].astype(float)
        val_pmf = z['val_probability'].astype(float)
        test_times = pd.DatetimeIndex(z['test_issue_time'].astype('datetime64[ns]'))
        test_truth = z['test_truth'].astype(float)
        test_pmf = z['test_probability'].astype(float)

    val_score = ef.tail_probability(val_pmf, ef.STORM_THRESHOLD)
    test_score = ef.tail_probability(test_pmf, ef.STORM_THRESHOLD)
    candidate = ef._evaluate_candidate(
        name='live_omni_gfz_pmf_tail_v2',
        description=('P(Kp>=5) из PMF LIVE 6h v2 ensemble 1995-2022: live-compatible '
                     'OMNI2 wind/IMF/Dst + GFZ Kp/SN/F10.7, расширенные причинные '
                     'rolling/anomaly/trend/Kp-event признаки + LGBM (tier/weighted) + '
                     'transformer + бинарные storm-специалисты P(Kp>=5/6/7/8) с '
                     'validation-only logit-стеком и tail-reconstruction PMF'),
        role='primary_live_pmf_tail_v2',
        val_times=val_times,
        val_truth=val_truth,
        val_score=val_score,
        test_times=test_times,
        test_truth=test_truth,
        test_score=test_score,
        fp_day_caps=list(fp_day_caps),
    )
    severity = {
        'model': candidate['name'],
        'thresholds': {},
        'note': (
            'Severity tails are evaluated at target-bin level with validation-only '
            'Platt calibration for each threshold. G4+ has very few validation events '
            'and is reported only as a low-confidence tail diagnostic.'
        ),
    }
    for threshold in ef.SEVERITY_THRESHOLDS:
        raw_val = ef.tail_probability(val_pmf, threshold)
        raw_test = ef.tail_probability(test_pmf, threshold)
        val_bins = ef.build_target_bins(val_times, val_truth, raw_val)
        test_bins = ef.build_target_bins(test_times, test_truth, raw_test)
        val_labels = val_bins['truth'].to_numpy(dtype=float) >= threshold
        test_labels = test_bins['truth'].to_numpy(dtype=float) >= threshold
        calibrator = ef.fit_calibrator(val_bins['score'].to_numpy(dtype=float), val_labels)
        val_cal = ef.apply_calibrator(val_bins['score'].to_numpy(dtype=float), calibrator)
        test_cal = ef.apply_calibrator(test_bins['score'].to_numpy(dtype=float), calibrator)
        key = f'{threshold:g}'
        severity['thresholds'][key] = {
            'label': ef.SEVERITY_LABELS[threshold],
            'val_positives_bins': int(val_labels.sum()),
            'test_positives_bins': int(test_labels.sum()),
            'insufficient_validation_sample': bool(
                val_labels.sum() < ef.MIN_VAL_EVENTS_FOR_SEVERITY),
            'calibration': calibrator,
            'val_raw': ef.ranking_calibration_metrics(
                val_labels, val_bins['score'].to_numpy(dtype=float)),
            'val_calibrated': ef.ranking_calibration_metrics(val_labels, val_cal),
            'test_raw': ef.ranking_calibration_metrics(
                test_labels, test_bins['score'].to_numpy(dtype=float)),
            'test_calibrated': ef.ranking_calibration_metrics(test_labels, test_cal),
        }

    val_bins = ef.build_target_bins(val_times, val_truth, val_score)
    test_bins = ef.build_target_bins(test_times, test_truth, test_score)
    val_calibrator = candidate['calibration']['model']
    val_bins['score'] = ef.apply_calibrator(val_bins['score'].to_numpy(dtype=float), val_calibrator)
    test_bins['score'] = ef.apply_calibrator(test_bins['score'].to_numpy(dtype=float), val_calibrator)
    threshold = candidate['alerts']['0.1']['threshold_fixed_from_validation']
    boot = {}
    for split, bins in (('val', val_bins), ('test', test_bins)):
        point = ef.alert_metrics(bins, threshold)
        boot[split] = {
            'point': point,
            'bootstrap': ef.bootstrap_summary(
                ef.episode_bootstrap(bins, threshold, n_boot=n_boot, seed=seed), point),
        }

    return {
        'candidate': candidate,
        'severity': severity,
        'bootstrap_cap_0.1': boot,
        'decision_note': (
            'Candidate was fixed on validation 2023 before test metrics were computed; '
            'test 2024-2025 is retrospective and not used for any further selection.'
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bundle', type=Path,
                    default=PACKAGE_ROOT / 'model' / 'ensemble_predictions.npz')
    ap.add_argument('--out', type=Path,
                    default=PACKAGE_ROOT / 'evaluation' / 'candidate_metrics.json')
    ap.add_argument('--n-boot', type=int, default=500)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    bundle = args.bundle if args.bundle.is_absolute() else PACKAGE_ROOT / args.bundle
    out = args.out if args.out.is_absolute() else PACKAGE_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)

    result = compute_candidate_metrics(bundle, n_boot=args.n_boot, seed=args.seed)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    candidate = result['candidate']
    print(f'Saved {out}')
    for split in ('val', 'test'):
        c = candidate[split]['calibrated']
        print(f"{split}: AP={c['ap']:.4f} AUC={c['auc']:.4f} "
              f"BSS={c['bss']:.4f} Brier={c['brier']:.4f}")
    for cap, entry in candidate['alerts'].items():
        for split in ('val', 'test'):
            m = entry[split]
            print(f"cap={cap} {split}: thr={entry['threshold_fixed_from_validation']:.4f} "
                  f"precision={m['precision']:.3f} recall={m['recall']:.3f} "
                  f"fp/day={m['false_alarms_per_day']:.3f} "
                  f"episode_recall={m['episode_recall']:.3f} "
                  f"({m['episodes_detected']}/{m['episodes']})")
    for key, entry in result['severity']['thresholds'].items():
        v, t = entry['val_calibrated'], entry['test_calibrated']
        print(f"Kp>={key}: val AP={v['ap']:.4f} AUC={v['auc']:.4f} BSS={v['bss']:.4f} | "
              f"test AP={t['ap']:.4f} AUC={t['auc']:.4f} BSS={t['bss']:.4f}")


if __name__ == '__main__':
    main()
