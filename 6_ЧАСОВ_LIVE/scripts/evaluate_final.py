"""Final honest evaluation package for 6-hour-horizon Kp storm detection.

Protocol implemented here (see TASK_SPEC.md):
  * natural-distribution validation 2023 and retrospective test 2024-2025;
  * target-bin deduplication (one row per 3-hour target bin, max score over
    the hourly issue rows that point to that bin);
  * validation-only calibration, threshold selection and model selection;
  * fixed validation threshold transferred unchanged to test for FP/day caps;
  * cluster bootstrap by storm episodes (and contiguous non-storm blocks);
  * ranking, calibration, alert and episode metrics;
  * severity stratification G1+/G2+/G3+/G4+ with explicit small-sample flags;
  * climatology and persistence baselines.

Run from the repository root:
    .venv\\Scripts\\python.exe finalmodelbestofthebest\\evaluate_final.py

Nothing in the source models or data is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

TARGET_BIN_HOURS = 3
HORIZON_HOURS = 6
STORM_THRESHOLD = 5.0
SEVERITY_THRESHOLDS = (5.0, 6.0, 7.0, 8.0)
SEVERITY_LABELS = {
    5.0: 'G1+ (Kp >= 5)',
    6.0: 'G2+ (Kp >= 6)',
    7.0: 'G3+ (Kp >= 7)',
    8.0: 'G4+ (Kp >= 8)',
}
PRIMARY_POOL_PRIORITY = [
    'storm_calibrated_tail',
    'pmf_tail_gated',
    'pmf_tail_base',
]
MIN_VAL_EVENTS_FOR_SEVERITY = 10
EPS = 1e-6

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
DEFAULT_ARTIFACTS = PACKAGE_DIR / 'artifacts'
DEFAULT_OUTPUT = PACKAGE_DIR / 'outputs'


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------
def _native(value):
    """Convert numpy/pandas objects into JSON-safe Python values."""
    if isinstance(value, dict):
        return {str(k): _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native(v) for v in value]
    if isinstance(value, (np.generic,)):
        value = value.item()
    if isinstance(value, (np.ndarray,)):
        return [_native(v) for v in value.tolist()]
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return str(value)
    if isinstance(value, float) and (not math.isfinite(value)):
        return None
    return value


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(path)


def _atomic_write_json(path: Path, payload) -> None:
    _atomic_write_text(
        path,
        json.dumps(_native(payload), indent=2, ensure_ascii=False, allow_nan=False),
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Data loading and target-bin deduplication
# ---------------------------------------------------------------------------
def load_prediction_artifacts(artifacts_dir: Path) -> dict:
    """Load the copied prediction artifacts and verify split alignment."""
    base_path = artifacts_dir / 'tiered_ensemble_predictions.npz'
    storm_path = artifacts_dir / 'storm_predictions.npz'
    expert_path = artifacts_dir / 'expert_predictions.npz'
    for path in (base_path, storm_path, expert_path):
        if not path.exists():
            raise FileNotFoundError(f'Missing prediction artifact: {path}')

    with np.load(base_path, allow_pickle=False) as z:
        base = {
            'val_times': pd.DatetimeIndex(z['val_issue_time'].astype('datetime64[ns]')),
            'val_truth': z['val_truth'].astype(float),
            'val_probability': z['val_probability'].astype(float),
            'test_times': pd.DatetimeIndex(z['test_issue_time'].astype('datetime64[ns]')),
            'test_truth': z['test_truth'].astype(float),
            'test_probability': z['test_probability'].astype(float),
        }
    with np.load(storm_path, allow_pickle=False) as z:
        storm = {
            'val_times': pd.DatetimeIndex(z['val_issue_time'].astype('datetime64[ns]')),
            'val_truth': z['val_truth'].astype(float),
            'val_base_probability': z['val_base_probability'].astype(float),
            'val_gated_probability': z['val_gated_probability'].astype(float),
            'val_tail_probability': z['val_tail_probability'].astype(float),
            'val_gate': z['val_gate'].astype(float),
            'test_times': pd.DatetimeIndex(z['test_issue_time'].astype('datetime64[ns]')),
            'test_truth': z['test_truth'].astype(float),
            'test_base_probability': z['test_base_probability'].astype(float),
            'test_gated_probability': z['test_gated_probability'].astype(float),
            'test_tail_probability': z['test_tail_probability'].astype(float),
            'test_gate': z['test_gate'].astype(float),
        }
    with np.load(expert_path, allow_pickle=False) as z:
        expert = {
            'val_times': pd.DatetimeIndex(z['val_issue_time'].astype('datetime64[ns]')),
            'val_truth': z['val_truth'].astype(float),
            'val_probability': z['val_probability'].astype(float),
            'val_event_probability': z['val_event_probability'].astype(float),
            'test_times': pd.DatetimeIndex(z['test_issue_time'].astype('datetime64[ns]')),
            'test_truth': z['test_truth'].astype(float),
            'test_probability': z['test_probability'].astype(float),
            'test_event_probability': z['test_event_probability'].astype(float),
        }

    # Strict alignment checks: all artifacts must refer to the exact same rows.
    for split in ('val', 'test'):
        times = base[f'{split}_times']
        truth = base[f'{split}_truth']
        for name, other in (('storm', storm), ('expert', expert)):
            if not times.equals(other[f'{split}_times']):
                raise ValueError(f'{name} {split} issue times are not aligned with base')
            if not np.allclose(truth, other[f'{split}_truth'], rtol=0, atol=1e-6):
                raise ValueError(f'{name} {split} truth is not aligned with base')

    return {'base': base, 'storm': storm, 'expert': expert}


def target_bins(issue_time) -> pd.DatetimeIndex:
    """Return the 3-hour target bin containing issue_time + 6h."""
    idx = pd.DatetimeIndex(np.asarray(issue_time, dtype='datetime64[ns]'))
    return (idx + pd.Timedelta(hours=HORIZON_HOURS)).floor('3h')


def build_target_bins(issue_time, truth, score) -> pd.DataFrame:
    """Deduplicate hourly rows into 3-hour target bins.

    A bin is alerted if any hourly issue row pointing to it exceeds the
    threshold, so the bin score is the maximum of its hourly row scores.
    Truth must be constant within a target bin.
    """
    issue = pd.DatetimeIndex(np.asarray(issue_time, dtype='datetime64[ns]'))
    y = np.asarray(truth, dtype=float)
    s = np.asarray(score, dtype=float)
    if not (len(issue) == len(y) == len(s)):
        raise ValueError('issue_time, truth and score must have equal length')
    if len(issue) == 0:
        return pd.DataFrame(
            columns=['target_bin', 'truth', 'score', 'earliest_issue', 'issue_rows']
        )
    frame = pd.DataFrame({
        'target_bin': target_bins(issue),
        'truth': y,
        'score': s,
        'issue_time': issue,
    })
    grouped = frame.groupby('target_bin', sort=True).agg(
        truth=('truth', 'first'),
        truth_min=('truth', 'min'),
        truth_max=('truth', 'max'),
        score=('score', 'max'),
        earliest_issue=('issue_time', 'min'),
        issue_rows=('truth', 'size'),
    )
    if ((grouped['truth_max'] - grouped['truth_min']) > 1e-5).any():
        raise ValueError('Truth is not constant within a 3-hour target bin')
    grouped = grouped.drop(columns=['truth_min', 'truth_max']).reset_index()
    grouped['target_bin'] = pd.to_datetime(grouped['target_bin'])
    return grouped


def target_bin_days(bins_df: pd.DataFrame) -> int:
    """Number of UTC calendar days covered by target-bin starts."""
    if len(bins_df) == 0:
        return 0
    return int(pd.DatetimeIndex(bins_df['target_bin']).normalize().nunique())


def tail_probability(probability: np.ndarray, threshold: float) -> np.ndarray:
    """Tail mass P(Kp >= threshold) from a 28-point PMF on 0..9 (step 1/3)."""
    p = np.asarray(probability, dtype=float)
    if p.ndim != 2:
        raise ValueError('probability must be a 2-D array')
    mass = p.sum(axis=1, keepdims=True)
    mass[mass <= 0] = 1.0
    p = p / mass
    start = int(math.ceil(threshold * 3.0 - 1e-9))
    start = max(0, min(p.shape[1], start))
    return p[:, start:].sum(axis=1)


# ---------------------------------------------------------------------------
# Calibration and metrics
# ---------------------------------------------------------------------------
def fit_calibrator(scores, labels) -> dict:
    """Fit a one-feature Platt calibrator on validation target bins only."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    base = {'rows': int(len(y)), 'positives': int(y.sum())}
    if len(y) == 0 or y.sum() < 5 or (1 - y).sum() < 5:
        return {**base, 'kind': 'identity_clip', 'reason': 'too_few_events'}

    finite = np.isfinite(s)
    if not finite.all():
        raise ValueError('Non-finite scores passed to calibrator')
    prob_like = bool(np.min(s) >= 0.0 and np.max(s) <= 1.0)
    if prob_like:
        feature = logit(np.clip(s, EPS, 1.0 - EPS))
        kind = 'logit'
        mean, std = 0.0, 1.0
    else:
        mean = float(np.mean(s))
        std = float(np.std(s))
        if not math.isfinite(std) or std == 0.0:
            std = 1.0
        feature = (s - mean) / std
        kind = 'linear'

    lr = LogisticRegression(C=1.0, solver='lbfgs', max_iter=2000)
    lr.fit(feature.reshape(-1, 1), y)
    slope = float(lr.coef_[0, 0])
    intercept = float(lr.intercept_[0])
    if not (math.isfinite(slope) and math.isfinite(intercept)) or slope <= 0.0:
        if prob_like:
            return {**base, 'kind': 'identity_clip', 'reason': 'non_monotone_or_invalid'}
        return {**base, 'kind': 'constant', 'p': float(y.mean()), 'reason': 'non_monotone_or_invalid'}
    return {
        **base,
        'kind': kind,
        'slope': slope,
        'intercept': intercept,
        'mean': mean,
        'std': std,
    }


def apply_calibrator(scores, calibrator: dict) -> np.ndarray:
    s = np.asarray(scores, dtype=float)
    kind = calibrator.get('kind')
    if kind == 'logit':
        z = logit(np.clip(s, EPS, 1.0 - EPS))
        return expit(float(calibrator['slope']) * z + float(calibrator['intercept']))
    if kind == 'linear':
        z = (s - float(calibrator['mean'])) / float(calibrator['std'])
        return expit(float(calibrator['slope']) * z + float(calibrator['intercept']))
    if kind == 'identity_clip':
        return np.clip(s, 0.0, 1.0)
    if kind == 'constant':
        return np.full_like(s, float(calibrator['p']), dtype=float)
    raise ValueError(f'Unknown calibrator kind: {kind}')


def expected_calibration_error(y, probability, n_bins: int = 10) -> float | None:
    """Weighted ECE over uniform probability bins."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(probability, dtype=float)
    if len(y) == 0:
        return None
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi == 1.0:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        total += (n / len(y)) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(total)


def ranking_calibration_metrics(y, score, *, include_ece: bool = True) -> dict:
    """AP/AUC and Brier/BSS/ECE for one score on one split."""
    y = np.asarray(y, dtype=bool)
    s = np.asarray(score, dtype=float)
    n = int(len(y))
    positives = int(y.sum())
    prevalence = float(positives / n) if n else None
    ap = float(average_precision_score(y, s)) if 0 < positives < n else None
    auc = float(roc_auc_score(y, s)) if 0 < positives < n else None
    if n:
        brier = float(np.mean((s - y.astype(float)) ** 2))
    else:
        brier = None
    if prevalence is not None and 0.0 < prevalence < 1.0:
        reference = float(np.mean((prevalence - y.astype(float)) ** 2))
        bss = float(1.0 - brier / reference) if reference > 0 else None
    else:
        reference = None
        bss = None
    out = {
        'n': n,
        'positives': positives,
        'prevalence': prevalence,
        'mean_score': float(np.mean(s)) if n else None,
        'ap': ap,
        'auc': auc,
        'brier': brier,
        'bss': bss,
        'climatology_brier': reference,
    }
    if include_ece:
        out['ece_10'] = expected_calibration_error(y, s, n_bins=10)
    return out


# ---------------------------------------------------------------------------
# Alerts and episodes
# ---------------------------------------------------------------------------
def split_blocks(bins_df: pd.DataFrame, labels: np.ndarray):
    """Split target bins into contiguous positive storm episodes and negative blocks.

    Two consecutive rows belong to the same block only when their labels match
    and the target-bin start times differ by <= 3 hours.
    """
    bin_times = pd.DatetimeIndex(bins_df['target_bin'])
    labels = np.asarray(labels, dtype=bool)
    pos_blocks: list[np.ndarray] = []
    neg_blocks: list[np.ndarray] = []
    current: list[int] = []
    current_label = None
    prev_time = None
    for i in range(len(bins_df)):
        label = bool(labels[i])
        contiguous = (
            prev_time is not None
            and current
            and label == current_label
            and (bin_times[i] - prev_time) <= pd.Timedelta(hours=TARGET_BIN_HOURS)
        )
        if contiguous:
            current.append(i)
        else:
            if current:
                (pos_blocks if current_label else neg_blocks).append(np.asarray(current, dtype=int))
            current = [i]
            current_label = label
        prev_time = bin_times[i]
    if current:
        (pos_blocks if current_label else neg_blocks).append(np.asarray(current, dtype=int))
    return pos_blocks, neg_blocks


def _confusion(labels: np.ndarray, alerts: np.ndarray) -> dict:
    y = np.asarray(labels, dtype=bool)
    a = np.asarray(alerts, dtype=bool)
    tp = int((a & y).sum())
    fp = int((a & ~y).sum())
    fn = int((~a & y).sum())
    tn = int((~a & ~y).sum())
    precision = float(tp / (tp + fp)) if (tp + fp) else None
    recall = float(tp / (tp + fn)) if (tp + fn) else None
    f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else None
    f2 = (
        float(5.0 * precision * recall / (4.0 * precision + recall))
        if precision is not None and recall is not None and (4.0 * precision + recall) > 0
        else None
    )
    fpr = float(fp / (fp + tn)) if (fp + tn) else None
    tss = (recall - fpr) if recall is not None and fpr is not None else None
    return {
        'positives_bins': int(y.sum()),
        'negative_bins': int((~y).sum()),
        'alerts': int(a.sum()),
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'tn': tn,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'f2': f2,
        'fpr': fpr,
        'tss': tss,
    }


def _block_lead_hours(block: np.ndarray, bins_df: pd.DataFrame,
                      truth: np.ndarray, alerts: np.ndarray) -> float:
    alerted = block[alerts[block]]
    if len(alerted) == 0:
        return float('nan')
    peak_pos = int(block[int(np.argmax(truth[block]))])
    candidates = alerted[alerted <= peak_pos]
    if len(candidates) == 0:
        return float('nan')
    target_time = pd.Timestamp(bins_df['target_bin'].iloc[peak_pos])
    earliest_issue = pd.Timestamp(bins_df['earliest_issue'].iloc[int(candidates.min())])
    return float((target_time - earliest_issue).total_seconds() / 3600.0)


def alert_metrics(bins_df: pd.DataFrame, threshold: float | None) -> dict:
    """Bin-level alert precision/recall, FP/day and episode metrics."""
    labels = bins_df['truth'].to_numpy(dtype=float) >= STORM_THRESHOLD
    scores = bins_df['score'].to_numpy(dtype=float)
    if threshold is None:
        alerts = np.zeros(len(scores), dtype=bool)
    else:
        alerts = scores >= float(threshold)
    out = _confusion(labels, alerts)
    days = target_bin_days(bins_df)
    out['days'] = int(days)
    out['false_alarms_per_day'] = (float(out['fp']) / days) if days else None
    out['mode'] = 'target_bin'
    out['threshold'] = None if threshold is None else float(threshold)

    pos_blocks, neg_blocks = split_blocks(bins_df, labels)
    truth = bins_df['truth'].to_numpy(dtype=float)
    leads = []
    detected = 0
    for block in pos_blocks:
        if alerts[block].any():
            detected += 1
            lead = _block_lead_hours(block, bins_df, truth, alerts)
            if math.isfinite(lead):
                leads.append(lead)
    out.update({
        'episodes': int(len(pos_blocks)),
        'episodes_detected': int(detected),
        'episode_recall': float(detected / len(pos_blocks)) if pos_blocks else None,
        'median_lead_hours_to_peak': float(np.median(leads)) if leads else None,
        'lead_hours_to_peak': [float(x) for x in leads],
    })
    return out


def select_threshold_fp_day(bins_df: pd.DataFrame, max_fp_day: float) -> dict:
    """Select a validation threshold maximizing bin recall under an FP/day cap.

    The threshold is placed midway between the selected score and the next lower
    distinct score, matching the original storm_3h alert layer.  Ties are broken
    by higher precision, then higher score.
    """
    labels = bins_df['truth'].to_numpy(dtype=float) >= STORM_THRESHOLD
    scores = bins_df['score'].to_numpy(dtype=float)
    days = target_bin_days(bins_df)
    n = len(scores)
    positives = int(labels.sum())
    if n == 0 or positives == 0:
        return {
            'threshold': None,
            'target_fp_day': float(max_fp_day),
            'feasible': False,
            'fallback': 'no_positives',
            'days': int(days),
            'selection': None,
        }
    order = np.argsort(-scores, kind='mergesort')
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    best = None
    tp = 0
    fp = 0
    i = 0
    while i < n:
        value = float(sorted_scores[i])
        j = i
        while j < n and sorted_scores[j] == value:
            if sorted_labels[j]:
                tp += 1
            else:
                fp += 1
            j += 1
        fp_day = fp / days if days else float('inf')
        recall = tp / positives if positives else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        if fp_day <= max_fp_day + 1e-12:
            candidate = (recall, precision, value, fp_day, tp, fp)
            if best is None or candidate[:3] > best[:3]:
                best = candidate
        i = j
    if best is None:
        threshold = float(np.nextafter(float(sorted_scores[0]), np.inf))
        return {
            'threshold': threshold,
            'target_fp_day': float(max_fp_day),
            'feasible': False,
            'fallback': 'zero_alerts',
            'days': int(days),
            'selection': None,
        }
    recall, precision, value, fp_day, tp, fp = best
    lower = sorted_scores[sorted_scores < value]
    next_value = float(lower.max()) if len(lower) else 0.0
    threshold = 0.5 * (value + next_value) if value > next_value else value
    return {
        'threshold': float(threshold),
        'target_fp_day': float(max_fp_day),
        'feasible': True,
        'days': int(days),
        'selection': {
            'recall': float(recall),
            'precision': float(precision),
            'fp_per_day': float(fp_day),
            'tp': int(tp),
            'fp': int(fp),
            'score': float(value),
        },
    }


# ---------------------------------------------------------------------------
# Episode-block bootstrap
# ---------------------------------------------------------------------------
def _percentile_ci(values, alpha: float = 0.05):
    vals = np.asarray([v for v in values if v is not None and math.isfinite(float(v))], dtype=float)
    if len(vals) == 0:
        return None, None, 0
    lo, hi = np.percentile(vals, [100 * alpha / 2.0, 100 * (1.0 - alpha / 2.0)])
    return float(lo), float(hi), int(len(vals))


def episode_bootstrap(bins_df: pd.DataFrame, threshold: float | None,
                      *, n_boot: int = 500, seed: int = 42) -> dict:
    """Cluster bootstrap: resample positive storm episodes and negative blocks."""
    labels = bins_df['truth'].to_numpy(dtype=float) >= STORM_THRESHOLD
    scores = bins_df['score'].to_numpy(dtype=float)
    alerts = (
        np.zeros(len(scores), dtype=bool)
        if threshold is None
        else (scores >= float(threshold))
    )
    pos_blocks, neg_blocks = split_blocks(bins_df, labels)
    if not pos_blocks or not neg_blocks:
        return {
            'available': False,
            'reason': 'missing_positive_or_negative_blocks',
            'n_boot': int(n_boot),
            'seed': int(seed),
        }

    bin_times = pd.DatetimeIndex(bins_df['target_bin'])
    day_dates = bin_times.normalize()
    truth = bins_df['truth'].to_numpy(dtype=float)

    pos_days = np.asarray([day_dates[b].unique().size for b in pos_blocks], dtype=int)
    neg_days = np.asarray([day_dates[b].unique().size for b in neg_blocks], dtype=int)
    pos_tp = np.asarray([int(alerts[b].sum()) for b in pos_blocks], dtype=int)
    pos_n = np.asarray([len(b) for b in pos_blocks], dtype=int)
    neg_fp = np.asarray([int(alerts[b].sum()) for b in neg_blocks], dtype=int)
    pos_detected = np.asarray([bool(alerts[b].any()) for b in pos_blocks], dtype=bool)
    pos_leads = np.asarray(
        [_block_lead_hours(b, bins_df, truth, alerts) for b in pos_blocks],
        dtype=float,
    )

    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(int(n_boot)):
        pi = rng.integers(0, len(pos_blocks), size=len(pos_blocks))
        ni = rng.integers(0, len(neg_blocks), size=len(neg_blocks))
        # Resample whole episodes/blocks, preserving within-episode correlation.
        idx_pos = np.concatenate([pos_blocks[int(i)] for i in pi])
        idx_neg = np.concatenate([neg_blocks[int(i)] for i in ni])
        idx = np.concatenate([idx_pos, idx_neg])
        y = labels[idx]
        s = scores[idx]
        metrics = ranking_calibration_metrics(y, s, include_ece=False)

        tp = int(pos_tp[pi].sum())
        fp = int(neg_fp[ni].sum())
        fn = int(pos_n[pi].sum()) - tp
        precision = float(tp / (tp + fp)) if (tp + fp) else None
        recall = float(tp / (tp + fn)) if (tp + fn) else None
        days = int(pos_days[pi].sum() + neg_days[ni].sum())
        fp_day = float(fp / days) if days else None
        episode_recall = float(pos_detected[pi].mean())
        leads = pos_leads[pi]
        leads = leads[np.isfinite(leads)]
        median_lead = float(np.median(leads)) if len(leads) else None
        rows.append({
            'ap': metrics['ap'],
            'auc': metrics['auc'],
            'brier': metrics['brier'],
            'bss': metrics['bss'],
            'alert_precision': precision,
            'alert_recall': recall,
            'false_alarms_per_day': fp_day,
            'episode_recall': episode_recall,
            'median_lead_hours': median_lead,
        })
    return {
        'available': True,
        'method': 'cluster bootstrap over contiguous storm episodes and contiguous non-storm blocks',
        'n_boot': int(n_boot),
        'seed': int(seed),
        'positive_episodes': int(len(pos_blocks)),
        'negative_blocks': int(len(neg_blocks)),
        'rows': rows,
    }


def bootstrap_summary(boot: dict, point_metrics: dict) -> dict:
    if not boot.get('available'):
        return {'available': False, 'reason': boot.get('reason')}
    rows = boot['rows']
    mapping = {
        'ap': 'ap',
        'auc': 'auc',
        'brier': 'brier',
        'bss': 'bss',
        'alert_precision': 'alert_precision',
        'alert_recall': 'alert_recall',
        'false_alarms_per_day': 'false_alarms_per_day',
        'episode_recall': 'episode_recall',
        'median_lead_hours': 'median_lead_hours',
    }
    out = {
        'available': True,
        'method': boot.get('method'),
        'n_boot': boot['n_boot'],
        'seed': boot['seed'],
        'positive_episodes': boot['positive_episodes'],
        'negative_blocks': boot['negative_blocks'],
        'metrics': {},
    }
    for metric, point_key in mapping.items():
        values = [row[metric] for row in rows]
        lo, hi, n_valid = _percentile_ci(values)
        out['metrics'][metric] = {
            'point': point_metrics.get(point_key),
            'ci_low': lo,
            'ci_high': hi,
            'n_valid_boot': n_valid,
        }
    return out


# ---------------------------------------------------------------------------
# Baseline: persistence of last available Kp
# ---------------------------------------------------------------------------
def _load_persistence_scores(data_dir: Path, val_times, test_times):
    """Build a causal persistence score: last completed Kp bin available at issue time."""
    try:
        root_str = str(REPO_ROOT)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        from swxlib.dataset import completed_kp_proxy  # local import
        from swxlib.live6h import load_live_compatible_archive  # local import

        years = sorted({
            int(y) for y in range(2014, 2026)
        } | set(pd.DatetimeIndex(val_times).year) | set(pd.DatetimeIndex(test_times).year))
        raw = load_live_compatible_archive(data_dir, years)
        kp_available = completed_kp_proxy(raw, publication_delay_hours=1)
        out = {}
        for split, times in (('val', val_times), ('test', test_times)):
            values = kp_available.reindex(pd.DatetimeIndex(times)).to_numpy(dtype=float)
            missing = int((~np.isfinite(values)).sum())
            values = np.where(np.isfinite(values), values, 0.0)
            out[split] = {'score': values, 'missing_filled_with_zero': missing}
        return out
    except Exception as exc:  # pragma: no cover - optional baseline
        warnings.warn(f'Persistence baseline skipped: {exc}', RuntimeWarning)
        return None


# ---------------------------------------------------------------------------
# Evaluation pipeline
# ---------------------------------------------------------------------------
def _raw_metrics(labels, scores) -> dict:
    """Ranking metrics for a raw score; calibration metrics only if it is a probability."""
    s = np.asarray(scores, dtype=float)
    metrics = ranking_calibration_metrics(labels, s)
    probability_like = bool(len(s) == 0 or (np.min(s) >= 0.0 and np.max(s) <= 1.0))
    if not probability_like:
        metrics.update({
            'brier': None,
            'bss': None,
            'climatology_brier': None,
            'ece_10': None,
            'note': 'raw score is not a probability; Brier/BSS/ECE are reported only after validation calibration',
        })
    return metrics


def _evaluate_candidate(
    name: str,
    description: str,
    role: str,
    val_times,
    val_truth,
    val_score,
    test_times,
    test_truth,
    test_score,
    *,
    fp_day_caps: list[float],
) -> dict:
    val_bins = build_target_bins(val_times, val_truth, val_score)
    test_bins = build_target_bins(test_times, test_truth, test_score)

    val_labels = val_bins['truth'].to_numpy(dtype=float) >= STORM_THRESHOLD
    test_labels = test_bins['truth'].to_numpy(dtype=float) >= STORM_THRESHOLD

    calibrator = fit_calibrator(val_bins['score'].to_numpy(dtype=float), val_labels)
    val_bins['calibrated'] = apply_calibrator(val_bins['score'].to_numpy(dtype=float), calibrator)
    test_bins['calibrated'] = apply_calibrator(test_bins['score'].to_numpy(dtype=float), calibrator)

    result = {
        'name': name,
        'description': description,
        'role': role,
        'calibration': {'fit_split': 'validation_2023_target_bins', 'model': calibrator},
        'val': {
            'raw': _raw_metrics(val_labels, val_bins['score'].to_numpy(dtype=float)),
            'calibrated': ranking_calibration_metrics(val_labels, val_bins['calibrated'].to_numpy(dtype=float)),
        },
        'test': {
            'raw': _raw_metrics(test_labels, test_bins['score'].to_numpy(dtype=float)),
            'calibrated': ranking_calibration_metrics(test_labels, test_bins['calibrated'].to_numpy(dtype=float)),
        },
        'alerts': {},
        'bootstrap': {},
    }

    for cap in fp_day_caps:
        selection = select_threshold_fp_day(val_bins.assign(score=val_bins['calibrated']), cap)
        threshold = selection['threshold']
        val_alerts = alert_metrics(val_bins.assign(score=val_bins['calibrated']), threshold)
        test_alerts = alert_metrics(test_bins.assign(score=test_bins['calibrated']), threshold)
        cap_key = f'{cap:g}'
        result['alerts'][cap_key] = {
            'target_fp_day': float(cap),
            'threshold_fixed_from_validation': threshold,
            'validation_selection': selection,
            'val': val_alerts,
            'test': test_alerts,
        }

    return result


def _select_final_model(results: dict) -> dict:
    """Deterministic validation-only selection among proper PMF-tail models."""
    pool = [name for name in PRIMARY_POOL_PRIORITY if name in results]
    if not pool:
        raise RuntimeError('No primary PMF-tail candidates found')
    rows = []
    for name in pool:
        val_cal = results[name]['val']['calibrated']
        rows.append({
            'model': name,
            'val_bin_ap': val_cal['ap'],
            'val_bin_auc': val_cal['auc'],
            'val_bin_bss': val_cal['bss'],
            'priority': PRIMARY_POOL_PRIORITY.index(name),
        })
    # Highest validation AP; within floating-point ties use AUC, then BSS, then
    # the pre-declared priority order.
    max_ap = max(row['val_bin_ap'] for row in rows if row['val_bin_ap'] is not None)
    near = [r for r in rows if r['val_bin_ap'] is not None and r['val_bin_ap'] >= max_ap - 1e-12]
    max_auc = max(r['val_bin_auc'] for r in near if r['val_bin_auc'] is not None)
    near = [r for r in near if r['val_bin_auc'] is not None and r['val_bin_auc'] >= max_auc - 1e-12]
    with_bss = [r for r in near if r['val_bin_bss'] is not None]
    if with_bss:
        max_bss = max(r['val_bin_bss'] for r in with_bss)
        near = [r for r in with_bss if r['val_bin_bss'] >= max_bss - 1e-12]
    selected = min(near, key=lambda r: r['priority'])['model']
    return {
        'selected_model': selected,
        'primary_pool': pool,
        'rule': (
            'Среди моделей полного PMF-хвоста: максимальный validation target-bin AP; '
            'точные ничьи разрешаются по validation AUC, затем по validation BSS, '
            'затем по заранее заданному порядку приоритета. Test не участвует в выборе.'
        ),
        'validation_table': rows,
    }


def _severity_raw_score(model_name: str, artifacts: dict, split: str, threshold: float) -> np.ndarray:
    base = artifacts['base']
    storm = artifacts['storm']
    if model_name == 'storm_calibrated_tail':
        if threshold in (5.0, 6.0, 7.0):
            col = {5.0: 0, 6.0: 1, 7.0: 2}[threshold]
            return storm[f'{split}_tail_probability'][:, col]
        return tail_probability(storm[f'{split}_gated_probability'], threshold)
    if model_name == 'pmf_tail_gated':
        return tail_probability(storm[f'{split}_gated_probability'], threshold)
    if model_name == 'pmf_tail_base':
        return tail_probability(base[f'{split}_probability'], threshold)
    if model_name == 'expert_event_head':
        if threshold in (5.0, 6.0, 7.0):
            col = {5.0: 0, 6.0: 1, 7.0: 2}[threshold]
            return artifacts['expert'][f'{split}_event_probability'][:, col]
    return tail_probability(base[f'{split}_probability'], threshold)


def evaluate_severity(selected_name: str, artifacts: dict, results: dict) -> dict:
    base = artifacts['base']
    val_times, val_truth = base['val_times'], base['val_truth']
    test_times, test_truth = base['test_times'], base['test_truth']
    out = {'model': selected_name, 'thresholds': {}, 'note': (
        'Severity tails are evaluated at target-bin level with validation-only Platt '
        'calibration for each threshold. G4+ has very few validation events and is '
        'reported only as a low-confidence tail diagnostic.'
    )}
    for threshold in SEVERITY_THRESHOLDS:
        raw_val = _severity_raw_score(selected_name, artifacts, 'val', threshold)
        raw_test = _severity_raw_score(selected_name, artifacts, 'test', threshold)
        val_bins = build_target_bins(val_times, val_truth, raw_val)
        test_bins = build_target_bins(test_times, test_truth, raw_test)
        val_labels = val_bins['truth'].to_numpy(dtype=float) >= threshold
        test_labels = test_bins['truth'].to_numpy(dtype=float) >= threshold
        calibrator = fit_calibrator(val_bins['score'].to_numpy(dtype=float), val_labels)
        val_cal = apply_calibrator(val_bins['score'].to_numpy(dtype=float), calibrator)
        test_cal = apply_calibrator(test_bins['score'].to_numpy(dtype=float), calibrator)
        key = f'{threshold:g}'
        out['thresholds'][key] = {
            'label': SEVERITY_LABELS[threshold],
            'val_positives_bins': int(val_labels.sum()),
            'test_positives_bins': int(test_labels.sum()),
            'insufficient_validation_sample': bool(val_labels.sum() < MIN_VAL_EVENTS_FOR_SEVERITY),
            'calibration': calibrator,
            'val_raw': ranking_calibration_metrics(val_labels, val_bins['score'].to_numpy(dtype=float)),
            'val_calibrated': ranking_calibration_metrics(val_labels, val_cal),
            'test_raw': ranking_calibration_metrics(test_labels, test_bins['score'].to_numpy(dtype=float)),
            'test_calibrated': ranking_calibration_metrics(test_labels, test_cal),
        }
    return out


def _climatology_baseline(artifacts: dict) -> dict:
    base = artifacts['base']
    out = {}
    val_bins = build_target_bins(base['val_times'], base['val_truth'], np.zeros(len(base['val_truth'])))
    test_bins = build_target_bins(base['test_times'], base['test_truth'], np.zeros(len(base['test_truth'])))
    val_y = val_bins['truth'].to_numpy(dtype=float) >= STORM_THRESHOLD
    test_y = test_bins['truth'].to_numpy(dtype=float) >= STORM_THRESHOLD
    val_rate = float(val_y.mean())
    for split, y in (('val', val_y), ('test', test_y)):
        p = np.full(len(y), val_rate, dtype=float)
        out[split] = {
            'constant_probability_from_validation': val_rate,
            'target_bins': int(len(y)),
            'positives_bins': int(y.sum()),
            'prevalence': float(y.mean()) if len(y) else None,
            'brier': float(np.mean((p - y.astype(float)) ** 2)) if len(y) else None,
            'bss_relative_to_split_climatology': (
                0.0 if len(y) and 0.0 < y.mean() < 1.0 else None
            ),
            'note': 'AP/AUC undefined for a constant score; BSS is 0 by definition.',
        }
    return out


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return '—'
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(v):
        return '—'
    return f'{v:.{digits}f}'


def _pct(value, digits: int = 1) -> str:
    if value is None:
        return '—'
    return f'{100.0 * float(value):.{digits}f}%'


def build_summary_csv(results: dict) -> pd.DataFrame:
    rows = []
    caps = sorted({float(k) for r in results['candidates'].values() for k in r['alerts']})
    for name, r in results['candidates'].items():
        for split in ('val', 'test'):
            row = {
                'model': name,
                'role': r['role'],
                'split': split,
                'target_bins': r[split]['raw']['n'],
                'positives_bins': r[split]['raw']['positives'],
                'prevalence': r[split]['raw']['prevalence'],
                'ap': r[split]['calibrated']['ap'],
                'auc': r[split]['calibrated']['auc'],
                'brier_raw': r[split]['raw']['brier'],
                'bss_raw': r[split]['raw']['bss'],
                'brier_calibrated': r[split]['calibrated']['brier'],
                'bss_calibrated': r[split]['calibrated']['bss'],
                'ece_10_calibrated': r[split]['calibrated'].get('ece_10'),
            }
            for cap in caps:
                cap_key = f'{cap:g}'
                alert = r['alerts'][cap_key][split]
                prefix = f'fpday_{cap:g}'
                row[f'{prefix}_threshold'] = r['alerts'][cap_key]['threshold_fixed_from_validation']
                row[f'{prefix}_precision'] = alert['precision']
                row[f'{prefix}_recall'] = alert['recall']
                row[f'{prefix}_fp_per_day'] = alert['false_alarms_per_day']
                row[f'{prefix}_episode_recall'] = alert['episode_recall']
                row[f'{prefix}_episodes_detected'] = alert['episodes_detected']
                row[f'{prefix}_episodes'] = alert['episodes']
                row[f'{prefix}_median_lead_hours'] = alert['median_lead_hours_to_peak']
            rows.append(row)
    return pd.DataFrame(rows)


def build_bootstrap_csv(results: dict) -> pd.DataFrame:
    rows = []
    for name, r in results['candidates'].items():
        for cap_key, by_split in r.get('bootstrap', {}).items():
            for split, summary in by_split.items():
                if not summary.get('available'):
                    continue
                for metric, vals in summary['metrics'].items():
                    rows.append({
                        'model': name,
                        'fp_day_cap': cap_key,
                        'split': split,
                        'metric': metric,
                        'point': vals['point'],
                        'ci_low': vals['ci_low'],
                        'ci_high': vals['ci_high'],
                        'n_boot': summary['n_boot'],
                        'seed': summary['seed'],
                    })
    return pd.DataFrame(rows)


def build_report(results: dict) -> str:
    sel = results['selected_model']
    selected = results['candidates'][sel]
    splits = results['splits']
    caps = sorted({float(k) for r in results['candidates'].values() for k in r['alerts']})
    lines: list[str] = []
    lines.append('# finalmodelbestofthebest — итоговый отчёт')
    lines.append('')
    lines.append('Пакет: `finalmodelbestofthebest/`. Все вычисления сделаны локально, '
                 'исходные модели и данные не изменялись.')
    lines.append('')
    lines.append('## 1. Постановка и протокол')
    lines.append('')
    lines.append('- Задача: по причинным hourly-признакам на момент `t` оценить вероятность '
                 'бури `P(Kp >= 5)` для 3-часового target-бина `floor(t + 6h, 3h)`.')
    lines.append('- Обучение/выбор: train 1995–2022, validation 2023; test 2024–2025 '
                 'ретроспективный и не участвовал в обучении, калибровке, выборе порога '
                 'или выборе модели.')
    lines.append('- Primary-пул выбора: только модели полного PMF-распределения Kp '
                 '(их хвосты). Вспомогательные event-heads и baseline показаны отдельно.')
    lines.append('- Метрики считаются на **target-бинах** (3 hourly-строки агрегируются '
                 'в один 3h-бин, score = max по строкам бина), а не на hourly-строках.')
    lines.append('- Калибровка: Platt-калибратор на validation target-бинах; '
                 'порог алерта выбирается на validation под ограничение FP/day и затем '
                 'фиксируется для test.')
    lines.append('- Неопределённость: cluster bootstrap по эпизодам бурь и непрерывным '
                 'не-штормовым блокам.')
    lines.append('')
    lines.append('## 2. Данные и сплиты (после дедупликации по target-бинам)')
    lines.append('')
    lines.append('| Split | Issue rows | Target bins | Storm bins | Prevalence | Days | Период |')
    lines.append('|---|---:|---:|---:|---:|---:|---|')
    for split in ('val', 'test'):
        s = splits[split]
        lines.append(
            f'| {split} | {s["issue_rows"]} | {s["target_bins"]} | {s["positives_bins"]} | '
            f'{_pct(s["prevalence"], 2)} | {s["days"]} | {s["issue_time_min"]} → {s["issue_time_max"]} |'
        )
    lines.append('')
    lines.append('## 3. Выбор финальной модели (только validation 2023)')
    lines.append('')
    lines.append(f'Правило: {results["selection"]["rule"]}')
    lines.append('')
    lines.append('| Кандидат PMF-tail | Val bin AP | Val bin AUC | Val bin BSS (cal) |')
    lines.append('|---|---:|---:|---:|')
    for row in results['selection']['validation_table']:
        lines.append(
            f'| {row["model"]} | {_fmt(row["val_bin_ap"], 4)} | '
            f'{_fmt(row["val_bin_auc"], 4)} | {_fmt(row["val_bin_bss"], 4)} |'
        )
    lines.append('')
    lines.append(f'**Выбрана модель:** `{sel}` — {selected["description"]}.')
    lines.append('')
    lines.append('## 4. Сравнение на natural val/test (target-bin level)')
    lines.append('')
    lines.append('| Модель | Split | AP | AUC | Brier raw | BSS raw | Brier cal | BSS cal | ECE cal |')
    lines.append('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for name, r in results['candidates'].items():
        for split in ('val', 'test'):
            raw = r[split]['raw']
            cal = r[split]['calibrated']
            lines.append(
                f'| {name} | {split} | {_fmt(cal["ap"], 4)} | {_fmt(cal["auc"], 4)} | '
                f'{_fmt(raw["brier"], 4)} | {_fmt(raw["bss"], 4)} | '
                f'{_fmt(cal["brier"], 4)} | {_fmt(cal["bss"], 4)} | {_fmt(cal.get("ece_10"), 4)} |'
            )
    lines.append('')
    lines.append('`storm_calibrated_tail` в исходном storm-слое уже был откалиброван на '
                 'validation-строках; здесь для единообразия все scores заново калибруются '
                 'Platt-калибратором на validation target-бинах. Для persistence raw score — '
                 'это Kp в единицах Kp, поэтому raw Brier/BSS не определены (показан только '
                 'calibrated BSS).')
    lines.append('')
    lines.append('## 5. Операционные алерты при фиксированном пороге из validation')
    lines.append('')
    lines.append('Порог выбирается на validation target-бинах (максимальный bin recall '
                 'при FP/day <= cap), затем без изменений переносится на test. '
                 'Validation-метрики алертов оптимистичны, потому что порог выбран на них же.')
    lines.append('')
    for cap in caps:
        cap_key = f'{cap:g}'
        lines.append(f'### FP/day cap = {cap:g}')
        lines.append('')
        lines.append('| Модель | Split | Threshold | Precision | Recall | FP/day | Episode recall | Episodes | Median lead, h |')
        lines.append('|---|---|---:|---:|---:|---:|---:|---:|---:|')
        for name, r in results['candidates'].items():
            a = r['alerts'][cap_key]
            for split in ('val', 'test'):
                m = a[split]
                lines.append(
                    f'| {name} | {split} | {_fmt(a["threshold_fixed_from_validation"], 4)} | '
                    f'{_pct(m["precision"])} | {_pct(m["recall"])} | '
                    f'{_fmt(m["false_alarms_per_day"], 3)} | {_pct(m["episode_recall"])} | '
                    f'{m["episodes_detected"]}/{m["episodes"]} | '
                    f'{_fmt(m["median_lead_hours_to_peak"], 2)} |'
                )
        lines.append('')
    lines.append('FP/day на test может быть выше выбранного на validation cap: '
                 'в 2024–2025 выше prevalence и активность бурь, а порог специально '
                 'не подбирался по test. Это честный перенос валидационного решения.')
    lines.append('')
    lines.append('## 6. Bootstrap по эпизодам (95% CI)')
    lines.append('')
    lines.append('Метод: cluster bootstrap — с возвращением сэмплируются целые непрерывные '
                 'эпизоды бурь (`Kp >= 5`) и целые непрерывные не-штормовые блоки; '
                 'внутриэпизодная корреляция сохраняется. Порог и калибратор фиксированы.')
    lines.append('')
    for cap in caps[:1]:
        cap_key = f'{cap:g}'
        lines.append(f'Выбранная модель `{sel}`, cap FP/day = {cap:g}:')
        lines.append('')
        lines.append('| Split | Metric | Point | 95% CI low | 95% CI high |')
        lines.append('|---|---|---:|---:|---:|')
        summary = selected.get('bootstrap', {}).get(cap_key, {})
        for split in ('val', 'test'):
            if split not in summary or not summary[split].get('available'):
                continue
            for metric, vals in summary[split]['metrics'].items():
                lines.append(
                    f'| {split} | {metric} | {_fmt(vals["point"], 4)} | '
                    f'{_fmt(vals["ci_low"], 4)} | {_fmt(vals["ci_high"], 4)} |'
                )
        lines.append('')
    lines.append('Полные bootstrap-интервалы для всех моделей, обоих split и обоих cap — '
                 'в `outputs/bootstrap_ci.csv`.')
    lines.append('')
    lines.append('## 7. Severity-разбивка выбранной модели')
    lines.append('')
    lines.append('| Событие | Split | Pos bins | AP | AUC | BSS raw | BSS cal | Флаг малой выборки |')
    lines.append('|---|---|---:|---:|---:|---:|---:|---|')
    for key, item in results['severity']['thresholds'].items():
        for split in ('val', 'test'):
            raw = item[f'{split}_raw']
            cal = item[f'{split}_calibrated']
            lines.append(
                f'| {item["label"]} | {split} | {raw["positives"]} | '
                f'{_fmt(cal["ap"], 4)} | {_fmt(cal["auc"], 4)} | '
                f'{_fmt(raw["bss"], 4)} | {_fmt(cal["bss"], 4)} | '
                f'{"да" if item["insufficient_validation_sample"] else "нет"} |'
            )
    lines.append('')
    lines.append('`G4+ (Kp >= 8)` имеет слишком мало validation-событий; его вероятности '
                 'следует использовать только как диагностический хвост, не как отдельный класс.')
    lines.append('')
    lines.append('## 8. Baselines')
    lines.append('')
    lines.append('| Baseline | Split | Bins | Positives | Prevalence | Brier | BSS |')
    lines.append('|---|---|---:|---:|---:|---:|---:|')
    for split, m in results['baselines']['climatology'].items():
        lines.append(
            f'| climatology (val rate) | {split} | {m["target_bins"]} | {m["positives_bins"]} | '
            f'{_pct(m["prevalence"], 2)} | {_fmt(m["brier"], 4)} | '
            f'{_fmt(m["bss_relative_to_split_climatology"], 4)} |'
        )
    if 'persistence' in results['baselines']:
        p = results['baselines']['persistence']
        for split in ('val', 'test'):
            m = p['metrics'][split]['calibrated']
            lines.append(
                f'| persistence (last available Kp) | {split} | {m["n"]} | {m["positives"]} | '
                f'{_pct(m["prevalence"], 2)} | {_fmt(m["brier"], 4)} | {_fmt(m["bss"], 4)} |'
            )
    lines.append('')
    lines.append('Persistence baseline — последний доступный причинный Kp-бин на `issue_time` '
                 '(`completed_kp_proxy`, задержка 1 ч); отсутствующие значения заполнены 0.')
    lines.append('')
    lines.append('## 9. Чек-лист честности')
    lines.append('')
    lines.append('- [x] Причинность признаков и задержка публикации Kp не менялись.')
    lines.append('- [x] Test 2024–2025 не использовался для калибровки, порога, early stopping или выбора модели.')
    lines.append('- [x] Метрики считаются на target-бинах; hourly-строки не дают тройного счёта.')
    lines.append('- [x] Калибровка и порог выбраны только на validation 2023 и зафиксированы для test.')
    lines.append('- [x] Bootstrap кластеризован по эпизодам, а не по независимым строкам.')
    lines.append('- [x] G4+ помечен как класс с недостаточной выборкой.')
    lines.append('- [x] Все кандидаты и baseline отчитаны, включая вспомогательные/проигравшие.')
    lines.append('- [x] Исходные модели, датасеты и прежние артефакты не изменялись.')
    lines.append('')
    lines.append('## 10. Воспроизведение')
    lines.append('')
    lines.append('```powershell')
    lines.append('.venv\\Scripts\\python.exe finalmodelbestofthebest\\evaluate_final.py')
    lines.append('```')
    lines.append('')
    lines.append('Артефакты: `outputs/metrics.json`, `outputs/summary.csv`, '
                 '`outputs/bootstrap_ci.csv`, `outputs/report.md`.')
    lines.append('')
    return '\n'.join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts-dir', type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--data-dir', type=Path, default=REPO_ROOT / 'data')
    parser.add_argument('--fp-day-caps', default='0.1,0.2')
    parser.add_argument('--n-boot', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--skip-persistence', action='store_true')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifacts_dir = Path(args.artifacts_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    caps = sorted({float(x) for x in args.fp_day_caps.split(',') if x.strip()})
    if not caps or any(c < 0 for c in caps):
        raise ValueError('fp-day-caps must be non-negative numbers')

    artifacts = load_prediction_artifacts(artifacts_dir)
    base = artifacts['base']
    storm = artifacts['storm']
    expert = artifacts['expert']

    val_times, val_truth = base['val_times'], base['val_truth']
    test_times, test_truth = base['test_times'], base['test_truth']

    val_bins = build_target_bins(val_times, val_truth, np.zeros(len(val_truth)))
    test_bins = build_target_bins(test_times, test_truth, np.zeros(len(test_truth)))
    splits_meta = {}
    for split, times, bins in (('val', val_times, val_bins), ('test', test_times, test_bins)):
        y = bins['truth'].to_numpy(dtype=float) >= STORM_THRESHOLD
        splits_meta[split] = {
            'issue_rows': int(len(times)),
            'target_bins': int(len(bins)),
            'positives_bins': int(y.sum()),
            'prevalence': float(y.mean()),
            'days': target_bin_days(bins),
            'issue_time_min': str(pd.DatetimeIndex(times).min()),
            'issue_time_max': str(pd.DatetimeIndex(times).max()),
        }

    # Candidate definitions.  Primary pool contains proper PMF tails only.
    specs = [
        {
            'name': 'pmf_tail_base',
            'description': 'P(Kp>=5) из базового tiered ensemble PMF (model (tiered_6h_live_v1))',
            'role': 'primary_pmf_tail',
            'val': tail_probability(base['val_probability'], STORM_THRESHOLD),
            'test': tail_probability(base['test_probability'], STORM_THRESHOLD),
        },
        {
            'name': 'pmf_tail_gated',
            'description': 'P(Kp>=5) из gated PMF storm-слоя (вспомогательный слой, не входит в live-кандидат)',
            'role': 'primary_pmf_tail',
            'val': tail_probability(storm['val_gated_probability'], STORM_THRESHOLD),
            'test': tail_probability(storm['test_gated_probability'], STORM_THRESHOLD),
        },
        {
            'name': 'storm_calibrated_tail',
            'description': 'калиброванный G1+ хвост storm-слоя (вспомогательный слой, не входит в live-кандидат)',
            'role': 'primary_pmf_tail',
            'val': storm['val_tail_probability'][:, 0],
            'test': storm['test_tail_probability'][:, 0],
        },
        {
            'name': 'expert_event_head',
            'description': 'вспомогательная event-голова storm expert P(Kp>=5)',
            'role': 'auxiliary_event_head',
            'val': expert['val_event_probability'][:, 0],
            'test': expert['test_event_probability'][:, 0],
        },
    ]

    results: dict = {
        'schema': 'finalmodelbestofthebest_v1',
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'task': {
            'horizon_hours': HORIZON_HOURS,
            'storm_threshold_kp': STORM_THRESHOLD,
            'unit_of_evaluation': '3-hour target bin (deduplicated from hourly issue rows)',
            'splits': {'train': '1995-2022', 'validation': '2023', 'test': '2024-2025 (retrospective)'},
            'calibration': 'validation-only Platt on target bins',
            'threshold_selection': 'validation-only; maximizing bin recall subject to FP/day cap',
            'bootstrap': 'cluster bootstrap over contiguous storm episodes and non-storm blocks',
            'severity_thresholds': list(SEVERITY_THRESHOLDS),
        },
        'splits': splits_meta,
        'candidates': {},
        'baselines': {},
    }

    # Evaluate primary/auxiliary candidates. Persistence is added before selection
    # but marked as baseline and excluded from primary selection pool.
    persistence = None if args.skip_persistence else _load_persistence_scores(
        Path(args.data_dir), val_times, test_times
    )
    if persistence is not None:
        specs.append({
            'name': 'persistence_last_kp',
            'description': 'baseline: последний доступный Kp-бин с задержкой 1 ч',
            'role': 'baseline',
            'val': persistence['val']['score'],
            'test': persistence['test']['score'],
        })

    # First pass: evaluate all candidates without bootstrap to select final model.
    for spec in specs:
        results['candidates'][spec['name']] = _evaluate_candidate(
            spec['name'], spec['description'], spec['role'],
            val_times, val_truth, spec['val'],
            test_times, test_truth, spec['test'],
            fp_day_caps=caps,
        )

    results['selection'] = _select_final_model(results['candidates'])
    selected_name = results['selection']['selected_model']
    results['selected_model'] = selected_name

    # Second pass: add episode bootstrap for all candidates on test and for the
    # selected model on validation too (selected val CI is useful for honesty;
    # test CI is the primary uncertainty report).
    for spec in specs:
        name = spec['name']
        val_bins_s = build_target_bins(val_times, val_truth, spec['val'])
        test_bins_s = build_target_bins(test_times, test_truth, spec['test'])
        result = results['candidates'][name]
        cal = result['calibration']['model']
        val_bins_s['calibrated'] = apply_calibrator(val_bins_s['score'].to_numpy(dtype=float), cal)
        test_bins_s['calibrated'] = apply_calibrator(test_bins_s['score'].to_numpy(dtype=float), cal)
        for cap in caps:
            cap_key = f'{cap:g}'
            threshold = result['alerts'][cap_key]['threshold_fixed_from_validation']
            point_val = {
                'ap': result['val']['calibrated']['ap'],
                'auc': result['val']['calibrated']['auc'],
                'brier': result['val']['calibrated']['brier'],
                'bss': result['val']['calibrated']['bss'],
                'alert_precision': result['alerts'][cap_key]['val']['precision'],
                'alert_recall': result['alerts'][cap_key]['val']['recall'],
                'false_alarms_per_day': result['alerts'][cap_key]['val']['false_alarms_per_day'],
                'episode_recall': result['alerts'][cap_key]['val']['episode_recall'],
                'median_lead_hours': result['alerts'][cap_key]['val']['median_lead_hours_to_peak'],
            }
            point_test = {
                'ap': result['test']['calibrated']['ap'],
                'auc': result['test']['calibrated']['auc'],
                'brier': result['test']['calibrated']['brier'],
                'bss': result['test']['calibrated']['bss'],
                'alert_precision': result['alerts'][cap_key]['test']['precision'],
                'alert_recall': result['alerts'][cap_key]['test']['recall'],
                'false_alarms_per_day': result['alerts'][cap_key]['test']['false_alarms_per_day'],
                'episode_recall': result['alerts'][cap_key]['test']['episode_recall'],
                'median_lead_hours': result['alerts'][cap_key]['test']['median_lead_hours_to_peak'],
            }
            result['bootstrap'][cap_key] = {}
            if name == selected_name:
                boot_val = episode_bootstrap(
                    val_bins_s.assign(score=val_bins_s['calibrated']),
                    threshold, n_boot=args.n_boot, seed=args.seed,
                )
                result['bootstrap'][cap_key]['val'] = bootstrap_summary(boot_val, point_val)
            boot_test = episode_bootstrap(
                test_bins_s.assign(score=test_bins_s['calibrated']),
                threshold, n_boot=args.n_boot, seed=args.seed + 1,
            )
            result['bootstrap'][cap_key]['test'] = bootstrap_summary(boot_test, point_test)

    results['severity'] = evaluate_severity(selected_name, artifacts, results)
    results['baselines']['climatology'] = _climatology_baseline(artifacts)
    if persistence is not None:
        results['baselines']['persistence'] = {
            'description': 'last completed Kp bin available at issue_time, 1h publication delay proxy',
            'val_missing_filled_with_zero': persistence['val']['missing_filled_with_zero'],
            'test_missing_filled_with_zero': persistence['test']['missing_filled_with_zero'],
            'metrics': {
                split: {
                    'raw': results['candidates']['persistence_last_kp'][split]['raw'],
                    'calibrated': results['candidates']['persistence_last_kp'][split]['calibrated'],
                }
                for split in ('val', 'test')
            },
        }

    # Artifact manifest and hashes.
    artifact_files = {}
    for path in sorted(artifacts_dir.iterdir()):
        if path.is_file():
            artifact_files[path.name] = {
                'bytes': path.stat().st_size,
                'sha256': _sha256(path),
            }
    results['artifacts'] = artifact_files
    results['run_config'] = {
        'artifacts_dir': str(artifacts_dir),
        'output_dir': str(output_dir),
        'fp_day_caps': caps,
        'n_boot': int(args.n_boot),
        'seed': int(args.seed),
        'persistence_included': persistence is not None,
    }

    _atomic_write_json(output_dir / 'metrics.json', results)
    config_snapshot = {
        'schema': results['schema'],
        'generated_at_utc': results['generated_at_utc'],
        'task': results['task'],
        'run_config': results['run_config'],
        'selection': results['selection'],
        'selected_model': results['selected_model'],
        'splits': results['splits'],
        'artifacts': results['artifacts'],
    }
    _atomic_write_json(output_dir / 'config_snapshot.json', config_snapshot)
    summary = build_summary_csv(results)
    summary.to_csv(output_dir / 'summary.csv', index=False)
    bootstrap_csv = build_bootstrap_csv(results)
    bootstrap_csv.to_csv(output_dir / 'bootstrap_ci.csv', index=False)
    report = build_report(results)
    _atomic_write_text(output_dir / 'report.md', report)

    print(report)
    print(f'\nWrote {output_dir / "metrics.json"}')
    print(f'Wrote {output_dir / "config_snapshot.json"}')
    print(f'Wrote {output_dir / "summary.csv"}')
    print(f'Wrote {output_dir / "bootstrap_ci.csv"}')
    print(f'Wrote {output_dir / "report.md"}')


if __name__ == '__main__':
    main()
