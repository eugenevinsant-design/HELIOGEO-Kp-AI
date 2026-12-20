"""Storm-focused layer for the 3-hour Kp forecast.

The layer is deliberately separate from the tiered base model.  It adds:

* a storm expert (a storm-weighted ``TieredTransformer`` with event heads,
  early-stopped on validation event skill and bagged over seeds);
* a causal LightGBM gate estimating the probability of a G1+ storm regime;
* a validation-selected soft mixture ``(1 - alpha*g) * p_base + alpha*g * p_expert``
  in which the expert is activated when ``g`` rises above a validation-selected
  threshold;
* validation-only logistic calibration of the G1+/G2+/G3+ tail probabilities;
* alert thresholds selected on validation target bins for fixed precision targets.

The test period is only transformed by parameters fitted on validation; it is
never passed to any fitting or selection routine in this module.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .probability import apply_temperature, normalize_mass
from .tiered_3h import (
    HORIZON,
    TOL_EPS,
    TieredConfig,
    TieredTransformer,
    _loader,
    _resolve_device,
    _seed_everything,
    prepare_data,
    tier_metrics,
    tier_point,
    tier_tolerance,
)

SCHEMA = 'storm_3h_v1'
EVENT_THRESHOLDS = (5, 6, 7)
TAIL_EPS = 1e-6


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class StormConfig:
    base_dir: str = 'models/tiered_3h_v1'
    output_dir: str = 'models/storm_3h_v1'
    data_dir: str = 'data'
    years_train: list[int] = field(default_factory=lambda: list(range(2014, 2023)))
    years_val: list[int] = field(default_factory=lambda: [2023])
    years_test: list[int] = field(default_factory=lambda: [2024, 2025])
    context_length: int = 72
    horizon: int = HORIZON
    observation_lag_hours: int = 1
    kp_publication_delay_hours: int = 1
    min_wind_coverage: float = 0.5
    max_wind_age_hours: int = 6

    # Storm expert (TieredTransformer with stronger storm/event emphasis).
    d_model: int = 128
    nhead: int = 8
    num_encoder_layers: int = 3
    dim_feedforward: int = 256
    dropout: float = 0.15
    activation: str = 'gelu'
    expert_active_weight: float = 1.8
    expert_storm_weight: float = 4.0
    expert_severe_weight: float = 6.0
    expert_event_weight: float = 1.0
    expert_under_weight: float = 2.0
    expert_nll_weight: float = 1.0
    expert_tier_weight: float = 1.0
    expert_crps_weight: float = 0.10
    expert_point_weight: float = 0.40
    expert_excess_weight: float = 0.15
    expert_epochs: int = 10
    expert_patience: int = 5
    expert_learning_rate: float = 2e-4
    expert_weight_decay: float = 1e-4
    expert_batch_size: int = 64
    expert_max_grad_norm: float = 1.0
    expert_seeds: tuple[int, ...] = (42, 142, 242)
    expert_early_stop_events: tuple[int, ...] = (5, 6, 7)

    # Causal storm-regime gate (LightGBM binary classifier).
    gate_rounds: int = 300
    gate_early_stopping: int = 30
    gate_learning_rate: float = 0.03
    gate_num_leaves: int = 15
    gate_min_data_in_leaf: int = 60
    gate_feature_fraction: float = 0.8
    gate_bagging_fraction: float = 0.8
    gate_lambda_l2: float = 5.0
    gate_seeds: tuple[int, ...] = (42, 142, 242)
    gate_event_threshold: float = 5.0

    # Validation-only mixture, calibration and alerts.
    mixture_alphas: tuple[float, ...] = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0)
    activation_thresholds: tuple[float, ...] = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
    max_tier_drop: float = 0.0025
    calibration_c: float = 1.0
    alert_precision_targets: dict[int, float] = field(
        default_factory=lambda: {5: 0.50, 6: 0.50, 7: 0.30}
    )

    threads: int = 6
    seed: int = 42
    device: str = 'cuda'
    num_workers: int = 0
    smoke: bool = False

    def __post_init__(self):
        if self.horizon != HORIZON:
            raise ValueError(f'This module is fixed to the {HORIZON}-hour horizon')
        if (self.context_length < 2 or self.nhead < 1 or self.d_model < 2 or
                self.d_model % self.nhead or self.d_model % 2):
            raise ValueError('Invalid transformer dimensions')
        if self.expert_epochs < 1 or self.expert_patience < 1:
            raise ValueError('Invalid expert training schedule')
        if (self.expert_batch_size < 1 or self.threads < 1 or self.gate_rounds < 1):
            raise ValueError('Invalid training configuration')
        if not self.expert_seeds or not self.gate_seeds:
            raise ValueError('At least one seed is required for each model family')
        self.expert_seeds = tuple(int(x) for x in self.expert_seeds)
        self.gate_seeds = tuple(int(x) for x in self.gate_seeds)
        self.expert_early_stop_events = tuple(int(x) for x in self.expert_early_stop_events)
        if not self.expert_early_stop_events or any(k not in EVENT_THRESHOLDS for k in self.expert_early_stop_events):
            raise ValueError('expert_early_stop_events must be a subset of (5, 6, 7)')
        for label, years in (('train', self.years_train), ('validation', self.years_val),
                             ('test', self.years_test)):
            if not years:
                raise ValueError(f'Empty {label} years')
            if len(set(int(y) for y in years)) != len(years):
                raise ValueError(f'Duplicate years in {label} split')
        self.years_train = sorted(int(y) for y in self.years_train)
        self.years_val = sorted(int(y) for y in self.years_val)
        self.years_test = sorted(int(y) for y in self.years_test)
        if not (self.years_train[-1] < self.years_val[0] and
                self.years_val[-1] < self.years_test[0]):
            raise ValueError('Train, validation and test years must be strictly ordered and disjoint')
        for name in ('expert_active_weight', 'expert_storm_weight', 'expert_severe_weight',
                     'expert_event_weight', 'expert_under_weight', 'expert_tier_weight',
                     'expert_crps_weight', 'expert_nll_weight', 'expert_point_weight'):
            if getattr(self, name) < 0:
                raise ValueError(f'{name} must be non-negative')
        if self.expert_learning_rate <= 0 or self.expert_weight_decay < 0:
            raise ValueError('Invalid expert optimizer settings')
        if self.gate_learning_rate <= 0 or self.gate_num_leaves < 2 or self.gate_early_stopping < 1:
            raise ValueError('Invalid gate LightGBM settings')
        if self.max_tier_drop < 0 or self.calibration_c <= 0:
            raise ValueError('Invalid calibration/mixture settings')
        self.mixture_alphas = tuple(float(x) for x in self.mixture_alphas)
        self.activation_thresholds = tuple(float(x) for x in self.activation_thresholds)
        if (not self.mixture_alphas or any(not (0.0 <= a <= 1.0) for a in self.mixture_alphas) or
                0.0 not in self.mixture_alphas):
            raise ValueError('mixture_alphas must contain 0.0 and lie in [0, 1]')
        if (not self.activation_thresholds or
                any(not (0.0 <= t < 1.0) for t in self.activation_thresholds) or
                0.0 not in self.activation_thresholds):
            raise ValueError('activation_thresholds must contain 0.0 and lie in [0, 1)')
        targets = {int(k): float(v) for k, v in self.alert_precision_targets.items()}
        if set(targets) != set(EVENT_THRESHOLDS) or any(not (0.0 < v <= 1.0) for v in targets.values()):
            raise ValueError('alert_precision_targets must define (0, 1] targets for 5, 6 and 7')
        self.alert_precision_targets = targets
        if self.gate_event_threshold not in EVENT_THRESHOLDS:
            raise ValueError('gate_event_threshold must be one of 5, 6, 7')

    def tiered_config(self) -> TieredConfig:
        return TieredConfig(
            data_dir=self.data_dir,
            years_train=list(self.years_train),
            years_val=list(self.years_val),
            years_test=list(self.years_test),
            context_length=self.context_length,
            horizon=self.horizon,
            observation_lag_hours=self.observation_lag_hours,
            kp_publication_delay_hours=self.kp_publication_delay_hours,
            min_wind_coverage=self.min_wind_coverage,
            max_wind_age_hours=self.max_wind_age_hours,
            d_model=self.d_model,
            nhead=self.nhead,
            num_encoder_layers=self.num_encoder_layers,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            activation=self.activation,
            nll_weight=self.expert_nll_weight,
            tier_weight=self.expert_tier_weight,
            crps_weight=self.expert_crps_weight,
            point_weight=self.expert_point_weight,
            wrong_weight=1.0,
            event_weight=self.expert_event_weight,
            under_weight=self.expert_under_weight,
            excess_weight=self.expert_excess_weight,
            active_weight=self.expert_active_weight,
            storm_weight=self.expert_storm_weight,
            severe_weight=self.expert_severe_weight,
            batch_size=self.expert_batch_size,
            learning_rate=self.expert_learning_rate,
            weight_decay=self.expert_weight_decay,
            epochs=self.expert_epochs,
            patience=self.expert_patience,
            max_grad_norm=self.expert_max_grad_norm,
            transformer_seeds=self.expert_seeds,
            seed=self.seed,
            device=self.device,
            num_workers=self.num_workers,
            output_dir=self.output_dir,
            # The storm layer applies its own smoke subsampling; keep the
            # underlying dataset untruncated so validation/test metrics remain
            # representative even in a smoke run.
            smoke=False,
        )


def config_from_dict(payload, *, output_dir=None):
    """Rebuild StormConfig from saved JSON, rejecting unknown keys."""
    known = {f.name for f in fields(StormConfig)}
    unknown = set(payload) - known
    if unknown:
        raise ValueError(f'Unknown saved config keys: {sorted(unknown)}')
    data = dict(payload)
    if output_dir is not None:
        data['output_dir'] = str(output_dir)
    # JSON returns string dictionary keys for alert targets.
    if 'alert_precision_targets' in data:
        data['alert_precision_targets'] = {
            int(k): float(v) for k, v in data['alert_precision_targets'].items()
        }
    return StormConfig(**data)


def prepare_storm_data(config: StormConfig):
    return prepare_data(config.tiered_config())


# ---------------------------------------------------------------------------
# Small numeric and metric helpers
# ---------------------------------------------------------------------------
def _native(value):
    if isinstance(value, dict):
        return {str(k): _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def tail_scores(probability):
    """Return base-rate tail probabilities P(Kp >= k) for k = 5, 6, 7."""
    p = normalize_mass(probability)
    return np.stack([p[:, int(k) * 3:].sum(axis=1) for k in EVENT_THRESHOLDS], axis=1)


def _safe_auc(labels, scores):
    y = np.asarray(labels, dtype=bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return None
    return float(roc_auc_score(y, scores))


def _safe_ap(labels, scores):
    y = np.asarray(labels, dtype=bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return None
    return float(average_precision_score(y, scores))


def _brier_skill(labels, probability):
    y = np.asarray(labels, dtype=float)
    p = np.asarray(probability, dtype=float)
    base = float(y.mean())
    brier = float(np.mean((p - y) ** 2))
    reference = float(np.mean((base - y) ** 2))
    return brier, (1.0 - brier / reference if reference > 0 else None)


def _safe_ratio(num, den):
    return float(num) / float(den) if den else None


def event_probability_summary(probability, truth):
    """Tail metrics and probability calibration diagnostics for G1+/G2+/G3+."""
    p = normalize_mass(probability)
    y = np.asarray(truth, dtype=float)
    tails = tail_scores(p)
    out = {}
    for idx, k in enumerate(EVENT_THRESHOLDS):
        labels = y >= k
        score = tails[:, idx]
        brier, bss = _brier_skill(labels, score)
        out[str(k)] = {
            'positives': int(labels.sum()),
            'negatives': int((~labels).sum()),
            'observed_rate': float(labels.mean()),
            'mean_probability': float(score.mean()),
            'mean_probability_given_event': (float(score[labels].mean()) if labels.any() else None),
            'mean_probability_given_no_event': (float(score[~labels].mean()) if (~labels).any() else None),
            'auc': _safe_auc(labels, score),
            'average_precision': _safe_ap(labels, score),
            'brier': brier,
            'brier_skill_score': bss,
        }
    aps = [out[str(k)]['average_precision'] for k in EVENT_THRESHOLDS]
    bsss = [out[str(k)]['brier_skill_score'] for k in EVENT_THRESHOLDS]
    out['mean_average_precision'] = (float(np.mean(aps)) if all(a is not None for a in aps) else None)
    out['mean_brier_skill_score'] = (float(np.mean(bsss)) if all(b is not None for b in bsss) else None)
    return out


def event_head_summary(event_probability, truth):
    """Metrics for the expert's direct G1+/G2+/G3+ event heads."""
    e = np.asarray(event_probability, dtype=float)
    y = np.asarray(truth, dtype=float)
    if e.ndim != 2 or e.shape[1] != len(EVENT_THRESHOLDS) or len(e) != len(y):
        raise ValueError('event_probability must align with truth and have three columns')
    out = {}
    for idx, k in enumerate(EVENT_THRESHOLDS):
        labels = y >= k
        score = e[:, idx]
        brier, bss = _brier_skill(labels, score)
        out[str(k)] = {
            'positives': int(labels.sum()),
            'observed_rate': float(labels.mean()),
            'mean_probability': float(score.mean()),
            'auc': _safe_auc(labels, score),
            'average_precision': _safe_ap(labels, score),
            'brier': brier,
            'brier_skill_score': bss,
        }
    return out


def _confusion(labels, alerts):
    y = np.asarray(labels, dtype=bool)
    a = np.asarray(alerts, dtype=bool)
    tp = int((a & y).sum())
    fp = int((a & ~y).sum())
    fn = int((~a & y).sum())
    tn = int((~a & ~y).sum())
    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    f1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else None
    f2 = (5.0 * precision * recall / (4.0 * precision + recall)
          if precision is not None and recall is not None and (4.0 * precision + recall) > 0 else None)
    fpr = _safe_ratio(fp, fp + tn)
    tss = (recall - fpr) if recall is not None and fpr is not None else None
    hss_den = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    hss = (2.0 * (tp * tn - fp * fn) / hss_den) if hss_den else None
    return {
        'positive': int(y.sum()),
        'negative': int((~y).sum()),
        'alerts': int(a.sum()),
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
        'precision': precision, 'recall': recall,
        'f1': f1, 'f2': f2, 'tss': tss, 'hss': hss,
        'false_alarm_ratio': (1.0 - precision) if precision is not None else None,
        'false_alarms_per_positive': _safe_ratio(fp, tp),
    }


def target_bins(times):
    """Return the 3-hour target bin containing ``issue_time + 3h``.

    The model predicts the Kp bin containing issue_time + 3h, so the bin is
    ``floor(issue_time + 3h, 3h)``.  Three hourly issue rows normally target
    the same 3-hour bin.
    """
    idx = pd.DatetimeIndex(np.asarray(times, dtype='datetime64[ns]'))
    return (idx + pd.Timedelta(hours=HORIZON)).floor('3h')


def group_target_bins(times, truth, score):
    """Aggregate hourly rows into target bins (truth constant, max score)."""
    t = pd.DatetimeIndex(np.asarray(times, dtype='datetime64[ns]'))
    y = np.asarray(truth, dtype=float)
    s = np.asarray(score, dtype=float)
    if not (len(t) == len(y) == len(s)):
        raise ValueError('times, truth and score must have the same length')
    if len(t) == 0:
        return pd.DataFrame(columns=['bin', 'truth', 'score', 'earliest_issue', 'rows'])
    bins = target_bins(t)
    frame = pd.DataFrame({'bin': bins, 'truth': y, 'score': s, 'issue': t})
    grouped = frame.groupby('bin', sort=True).agg(
        truth=('truth', 'first'),
        truth_min=('truth', 'min'),
        truth_max=('truth', 'max'),
        score=('score', 'max'),
        earliest_issue=('issue', 'min'),
        rows=('truth', 'size'),
    )
    if ((grouped['truth_max'] - grouped['truth_min']) > 1e-5).any():
        raise ValueError('Truth is not constant within a 3-hour target bin')
    return grouped.drop(columns=['truth_min', 'truth_max']).reset_index()


def _episode_metrics(grouped, labels, alerts):
    """Episode detection and lead time for contiguous event target bins."""
    bins = list(grouped['bin'])
    truth = grouped['truth'].to_numpy(dtype=float)
    earliest_issue = list(grouped['earliest_issue'])
    labels = np.asarray(labels, dtype=bool)
    alerts = np.asarray(alerts, dtype=bool)
    episodes = []
    current = []
    prev_bin = None
    for i, lab in enumerate(labels):
        if not lab:
            prev_bin = None
            continue
        if prev_bin is not None and (bins[i] - prev_bin) <= pd.Timedelta(hours=3):
            current.append(i)
        else:
            if current:
                episodes.append(current)
            current = [i]
        prev_bin = bins[i]
    if current:
        episodes.append(current)
    detected = 0
    leads = []
    for ep in episodes:
        alerted = [i for i in ep if alerts[i]]
        if not alerted:
            continue
        detected += 1
        peak_truth = max(truth[i] for i in ep)
        peak_idx = next(i for i in ep if truth[i] == peak_truth)
        # Use the earliest alert issued for any bin up to the peak bin.
        candidates = [i for i in alerted if i <= peak_idx]
        if candidates:
            first = min(earliest_issue[i] for i in candidates)
            leads.append((bins[peak_idx] - first).total_seconds() / 3600.0)
    return {
        'episodes': int(len(episodes)),
        'episodes_detected': int(detected),
        'episode_recall': _safe_ratio(detected, len(episodes)),
        'median_lead_hours_to_peak': (float(np.median(leads)) if leads else None),
        'lead_hours_to_peak': [float(x) for x in leads],
    }


def row_alert_metrics(times, truth, score, threshold, k):
    """Hourly-row alert metrics at a fixed probability threshold."""
    y = np.asarray(truth, dtype=float) >= k
    s = np.asarray(score, dtype=float)
    if threshold is None:
        alerts = np.zeros(len(s), dtype=bool)
    else:
        alerts = s >= float(threshold)
    out = _confusion(y, alerts)
    out.update({'mode': 'row', 'threshold': (None if threshold is None else float(threshold))})
    days = pd.DatetimeIndex(np.asarray(times, dtype='datetime64[ns]')).normalize().nunique()
    out['false_alarms_per_day'] = _safe_ratio(out['fp'], days)
    return out


def bin_alert_metrics(times, truth, score, threshold, k):
    """Alert metrics per 3-hour target bin plus episode-level diagnostics."""
    grouped = group_target_bins(times, truth, score)
    labels = grouped['truth'].to_numpy(dtype=float) >= k
    scores = grouped['score'].to_numpy(dtype=float)
    if threshold is None:
        alerts = np.zeros(len(scores), dtype=bool)
    else:
        alerts = scores >= float(threshold)
    out = _confusion(labels, alerts)
    out.update({'mode': 'bin', 'threshold': (None if threshold is None else float(threshold)),
                'target_bins': int(len(grouped))})
    times_idx = pd.DatetimeIndex(np.asarray(times, dtype='datetime64[ns]'))
    days = times_idx.normalize().nunique()
    out['false_alarms_per_day'] = _safe_ratio(out['fp'], days)
    out.update(_episode_metrics(grouped, labels, alerts))
    return out


def select_alert_threshold(times, truth, score, k, precision_target):
    """Pick a threshold on validation target bins for a precision target.

    Among thresholds whose bin-level precision is at least ``precision_target``,
    the one with the highest recall is selected (ties: higher precision, then
    higher threshold).  If no threshold reaches the target, the threshold with
    the best F2 score is used and ``target_met`` is False.

    The returned threshold is placed midway between the selected validation
    score and the next lower distinct validation score.  It selects exactly the
    same validation bins as the selected score while leaving a margin against
    float32 rounding when predictions are reloaded from artifacts.
    """
    if not (0.0 < precision_target <= 1.0):
        raise ValueError('precision_target must be in (0, 1]')
    grouped = group_target_bins(times, truth, score)
    if len(grouped) == 0 or (grouped['truth'] >= k).sum() == 0:
        return {'threshold': None, 'target_precision': float(precision_target),
                'target_met': False, 'fallback': 'no_positives',
                'validation': bin_alert_metrics(times, truth, score, None, k)}
    labels = (grouped['truth'].to_numpy(dtype=float) >= k)
    scores = grouped['score'].to_numpy(dtype=float)
    order = np.argsort(-scores, kind='mergesort')
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    n = len(scores)
    positives = int(labels.sum())
    feasible = None
    fallback = None
    tp = 0
    fp = 0
    idx = 0
    while idx < n:
        value = sorted_scores[idx]
        j = idx
        while j < n and sorted_scores[j] == value:
            if sorted_labels[j]:
                tp += 1
            else:
                fp += 1
            j += 1
        alerts = tp + fp
        precision = tp / alerts if alerts else 0.0
        recall = tp / positives if positives else 0.0
        # F2 favors recall over precision.
        f2 = (5.0 * precision * recall / (4.0 * precision + recall)
              if (4.0 * precision + recall) > 0 else 0.0)
        next_value = float(sorted_scores[j]) if j < n else 0.0
        candidate = (float(value), float(precision), float(recall), float(f2),
                     int(tp), int(fp), int(alerts), next_value)
        fallback_score = (f2, recall, precision, float(value))
        if fallback is None or fallback_score > fallback[0]:
            fallback = (fallback_score, candidate)
        if precision >= precision_target - 1e-12:
            feasible_score = (recall, precision, float(value))
            if feasible is None or feasible_score > feasible[0]:
                feasible = (feasible_score, candidate)
        idx = j
    used = feasible[1] if feasible is not None else fallback[1]
    selected_value, next_value = float(used[0]), float(used[7])
    threshold = 0.5 * (selected_value + next_value) if selected_value > next_value else selected_value
    return {
        'threshold': float(threshold),
        'target_precision': float(precision_target),
        'target_met': feasible is not None,
        'fallback': None if feasible is not None else 'best_f2',
        'selection_precision': used[1],
        'selection_recall': used[2],
        'validation': bin_alert_metrics(times, truth, score, threshold, k),
    }


# ---------------------------------------------------------------------------
# Tail calibration
# ---------------------------------------------------------------------------
def fit_tail_calibrator(probability, truth, k, *, C=1.0):
    """Fit a one-feature logistic tail calibrator on validation only."""
    if not (0.0 < C):
        raise ValueError('C must be positive')
    tails = tail_scores(probability)[:, EVENT_THRESHOLDS.index(int(k))]
    y = (np.asarray(truth, dtype=float) >= k).astype(int)
    base = {'threshold': int(k), 'C': float(C), 'rows': int(len(y)),
            'positives': int(y.sum())}
    if y.sum() < 5 or (1 - y).sum() < 5:
        return {**base, 'identity': True, 'slope': 1.0, 'intercept': 0.0,
                'reason': 'too_few_events'}
    x = logit(np.clip(tails, TAIL_EPS, 1.0 - TAIL_EPS)).reshape(-1, 1)
    lr = LogisticRegression(C=float(C), solver='lbfgs', max_iter=1000)
    lr.fit(x, y)
    slope = float(lr.coef_[0, 0])
    intercept = float(lr.intercept_[0])
    if not (math.isfinite(slope) and math.isfinite(intercept)) or slope <= 0.0:
        return {**base, 'identity': True, 'slope': 1.0, 'intercept': 0.0,
                'reason': 'non_monotone_or_invalid'}
    return {**base, 'identity': False, 'slope': slope, 'intercept': intercept}


def apply_tail_calibrator(tails, calibrator):
    raw = np.clip(np.asarray(tails, dtype=float), 0.0, 1.0)
    if calibrator.get('identity'):
        return raw
    z = logit(np.clip(raw, TAIL_EPS, 1.0 - TAIL_EPS))
    return expit(float(calibrator['slope']) * z + float(calibrator['intercept']))


def apply_tail_calibrators(probability, calibrators):
    tails = tail_scores(probability)
    out = np.empty_like(tails)
    for idx, k in enumerate(EVENT_THRESHOLDS):
        out[:, idx] = apply_tail_calibrator(tails[:, idx], calibrators[str(k)])
    return out


def fit_storm_temperature(probability, truth):
    """Validation-only temperature minimizing mean G1+/G2+/G3+ tail Brier."""
    p = normalize_mass(probability)
    y = np.asarray(truth, dtype=float)
    grid = np.unique(np.r_[1.0, np.geomspace(0.5, 4.0, 57)])
    best = None
    for temperature in grid:
        z = apply_temperature(p, float(temperature))
        tails = tail_scores(z)
        brier = float(np.mean([
            np.mean((tails[:, idx] - (y >= k)) ** 2)
            for idx, k in enumerate(EVENT_THRESHOLDS)
        ]))
        score = (brier, abs(math.log(float(temperature))))
        if best is None or score < best[0]:
            best = (score, float(temperature))
    return best[1]


# ---------------------------------------------------------------------------
# Storm expert (TieredTransformer with storm-weighted event loss)
# ---------------------------------------------------------------------------
def storm_skill_score(probability, truth, events=EVENT_THRESHOLDS):
    """Mean validation average precision of the PMF tails over storm events."""
    y = np.asarray(truth, dtype=float)
    tails = tail_scores(probability)
    values = []
    for k in events:
        aps = _safe_ap(y >= k, tails[:, EVENT_THRESHOLDS.index(int(k))])
        if aps is not None:
            values.append(aps)
    return float(np.mean(values)) if values else 0.0


def event_head_skill_score(event_probability, truth, events=EVENT_THRESHOLDS):
    """Mean validation average precision of the expert event heads."""
    y = np.asarray(truth, dtype=float)
    e = np.asarray(event_probability, dtype=float)
    if e.ndim != 2 or e.shape[1] != len(EVENT_THRESHOLDS):
        raise ValueError('event_probability must have three columns')
    values = []
    for k in events:
        aps = _safe_ap(y >= k, e[:, EVENT_THRESHOLDS.index(int(k))])
        if aps is not None:
            values.append(aps)
    return float(np.mean(values)) if values else 0.0


def expert_selection_score(probability, event_probability, truth, events=EVENT_THRESHOLDS):
    """Storm-focused checkpoint score: event heads primary, PMF tails auxiliary."""
    return float(event_head_skill_score(event_probability, truth, events) +
                 0.5 * storm_skill_score(probability, truth, events))


@torch.no_grad()
def predict_expert(model, loader, device):
    """Return validation/test PMF, event-head probabilities and truth."""
    model.eval()
    probs, events, truths = [], [], []
    total, count = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        output = model(batch['context'])
        loss = model.compute_loss(output, batch)['total']
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite expert validation loss')
        n = len(batch['context'])
        total += float(loss) * n
        count += n
        probs.append(F.softmax(output['logits'].float(), dim=-1).cpu().numpy())
        events.append(torch.sigmoid(output['event_logits'].float()).cpu().numpy())
        truths.append(batch['kp_targets'][:, 0].cpu().numpy())
    return {
        'probability': normalize_mass(np.concatenate(probs, axis=0)),
        'event_probability': np.concatenate(events, axis=0),
        'truth': np.concatenate(truths, axis=0).astype(float),
        'loss': total / count if count else None,
    }


def _smoke_train_positions(dataset, truths, seed, total=3000):
    """Event-preserving deterministic subsample for smoke training."""
    rng = np.random.default_rng(seed)
    y = np.asarray(truths, dtype=float)
    event_idx = np.flatnonzero(y >= 4.0)
    quiet_idx = np.flatnonzero(y < 4.0)
    take_event = event_idx if len(event_idx) <= total // 2 else rng.choice(event_idx, total // 2, replace=False)
    remaining = max(total - len(take_event), 0)
    take_quiet = (quiet_idx if len(quiet_idx) <= remaining else
                  rng.choice(quiet_idx, remaining, replace=False))
    picked = np.sort(np.r_[take_event, take_quiet].astype(int))
    return dataset.issue_positions[picked]


def train_storm_expert(config: StormConfig, data, outdir=None, progress=True):
    """Train storm-weighted transformer seeds; select checkpoint on validation."""
    outdir = Path(outdir or Path(config.output_dir) / 'expert')
    outdir.mkdir(parents=True, exist_ok=True)
    tcfg = config.tiered_config()
    device = _resolve_device(config.device)
    train_ds = data['datasets']['train']
    val_ds = data['datasets']['val']
    test_ds = data['datasets']['test']
    if config.smoke:
        train_truth = data['parts']['train'][1][config.horizon].to_numpy(dtype=float)
        train_ds.issue_positions = _smoke_train_positions(train_ds, train_truth, config.seed, total=3000)
    if progress:
        print(f'Storm expert device={device}; features={train_ds.n_features}; '
              f'rows={len(train_ds)}/{len(val_ds)}/{len(test_ds)}', flush=True)
    val_loader = _loader(val_ds, config.expert_batch_size, False, config.seed, config.num_workers)
    test_loader = _loader(test_ds, config.expert_batch_size, False, config.seed, config.num_workers)
    epochs = 1 if config.smoke else config.expert_epochs
    bag_val, bag_test, bag_event_val, bag_event_test = [], [], [], []
    checkpoints, histories = [], []
    val_truth_ref = None
    test_truth_ref = None
    for seed in config.expert_seeds:
        _seed_everything(seed)
        model = TieredTransformer(tcfg, train_ds.n_features).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg.learning_rate,
                                      weight_decay=tcfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        train_loader = DataLoader(train_ds, batch_size=config.expert_batch_size, shuffle=True,
                                  num_workers=config.num_workers, generator=torch.Generator().manual_seed(seed),
                                  pin_memory=torch.cuda.is_available())
        best_score, best_loss, best_state, best_epoch, stale = -1.0, float('inf'), None, None, 0
        history = []
        for epoch in range(1, epochs + 1):
            model.train()
            total, count = 0.0, 0
            started = time.time()
            for batch in train_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                loss = model.compute_loss(model(batch['context']), batch)['total']
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite storm expert training loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.max_grad_norm,
                                                error_if_nonfinite=True)
                optimizer.step()
                n = len(batch['context'])
                total += float(loss.detach()) * n
                count += n
            scheduler.step()
            val = predict_expert(model, val_loader, device)
            pmf_skill = storm_skill_score(val['probability'], val['truth'], config.expert_early_stop_events)
            event_skill = event_head_skill_score(val['event_probability'], val['truth'],
                                                  config.expert_early_stop_events)
            skill = expert_selection_score(val['probability'], val['event_probability'], val['truth'],
                                           config.expert_early_stop_events)
            point = tier_point(val['probability'])
            tier_acc = float((np.abs(point - val['truth']) <= tier_tolerance(val['truth']) + TOL_EPS).mean())
            entry = {
                'epoch': epoch,
                'train_loss': total / count if count else None,
                'val_loss': val['loss'],
                'val_storm_skill': skill,
                'val_pmf_skill': pmf_skill,
                'val_event_head_skill': event_skill,
                'val_tier_accuracy': tier_acc,
                'seconds': time.time() - started,
            }
            history.append(entry)
            if progress:
                tails = tail_scores(val['probability'])
                aps = [round(_safe_ap(val['truth'] >= k, tails[:, idx]) or 0.0, 4)
                       for idx, k in enumerate(EVENT_THRESHOLDS)]
                ev_aps = [round(_safe_ap(val['truth'] >= k, val['event_probability'][:, idx]) or 0.0, 4)
                          for idx, k in enumerate(EVENT_THRESHOLDS)]
                print(f'  expert seed {seed} epoch {epoch}/{epochs}: train={entry["train_loss"]:.4f} '
                      f'val_loss={entry["val_loss"]:.4f} PMF_AP5/6/7={aps} '
                      f'event_AP5/6/7={ev_aps} skill={skill:.4f} '
                      f'tier={tier_acc:.4f} ({entry["seconds"]:.0f}s)', flush=True)
            score = (skill, -val['loss'])
            if best_state is None or score > (best_score, -best_loss):
                best_score, best_loss, best_epoch = skill, val['loss'], epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= config.expert_patience:
                    break
        if best_state is None:
            raise RuntimeError('Storm expert training produced no checkpoint')
        model.load_state_dict(best_state)
        val = predict_expert(model, val_loader, device)
        test = predict_expert(model, test_loader, device)
        if val_truth_ref is None:
            val_truth_ref = val['truth']
            test_truth_ref = test['truth']
        elif (not np.allclose(val_truth_ref, val['truth'], rtol=0, atol=1e-6) or
              not np.allclose(test_truth_ref, test['truth'], rtol=0, atol=1e-6)):
            raise ValueError('Storm expert validation/test truth changed between seeds')
        bag_val.append(val['probability'])
        bag_test.append(test['probability'])
        bag_event_val.append(val['event_probability'])
        bag_event_test.append(test['event_probability'])
        file_name = f'storm_expert_seed{seed}.pt'
        payload = {
            'schema': SCHEMA,
            'config': asdict(config),
            'tiered_config': asdict(tcfg),
            'n_features': train_ds.n_features,
            'scaler': train_ds.scaler.state_dict(),
            'feature_columns': list(train_ds.feature_columns),
            'model_state': best_state,
            'history': history,
            'best_epoch': int(best_epoch),
            'best_val_storm_skill': float(best_score),
            'best_val_pmf_skill': float(storm_skill_score(
                val['probability'], val['truth'], config.expert_early_stop_events)),
            'best_val_event_head_skill': float(event_head_skill_score(
                val['event_probability'], val['truth'], config.expert_early_stop_events)),
            'archive_revision_aware': False,
            'smoke': bool(config.smoke),
        }
        path = outdir / file_name
        tmp = path.with_suffix('.tmp')
        torch.save(payload, tmp)
        tmp.replace(path)
        checkpoints.append({
            'seed': int(seed), 'file': file_name, 'best_epoch': int(best_epoch),
            'best_val_storm_skill': float(best_score),
        })
        histories.append({'seed': int(seed), 'history': history})
    val_prob = normalize_mass(np.mean(np.stack(bag_val, axis=0), axis=0))
    test_prob = normalize_mass(np.mean(np.stack(bag_test, axis=0), axis=0))
    val_times = np.asarray([data['raw'].index[p] for p in val_ds.issue_positions], dtype='datetime64[ns]')
    test_times = np.asarray([data['raw'].index[p] for p in test_ds.issue_positions], dtype='datetime64[ns]')
    return {
        'schema': SCHEMA,
        'models': checkpoints,
        'seeds': [int(s) for s in config.expert_seeds],
        'val_times': val_times,
        'val_truth': val_truth_ref,
        'val_probability': val_prob,
        'val_event_probability': np.mean(np.stack(bag_event_val, axis=0), axis=0),
        'test_times': test_times,
        'test_truth': test_truth_ref,
        'test_probability': test_prob,
        'test_event_probability': np.mean(np.stack(bag_event_test, axis=0), axis=0),
        'history': histories,
    }


# ---------------------------------------------------------------------------
# Causal gate (LightGBM binary storm-regime classifier)
# ---------------------------------------------------------------------------
def train_gate_bag(config: StormConfig, data, outdir=None, progress=True):
    """Train a causal LightGBM gate for the storm-regime event on train only."""
    import lightgbm as lgb
    outdir = Path(outdir or Path(config.output_dir) / 'gate')
    outdir.mkdir(parents=True, exist_ok=True)
    tr, ytr = data['parts']['train']
    va, yva = data['parts']['val']
    te, yte = data['parts']['test']
    cols = [c for c in tr.columns if tr[c].notna().any()]
    xtr = tr[cols].to_numpy(dtype=np.float32)
    xva = va[cols].to_numpy(dtype=np.float32)
    xte = te[cols].to_numpy(dtype=np.float32)
    ytr_v = ytr[config.horizon].to_numpy(dtype=float)
    yva_v = yva[config.horizon].to_numpy(dtype=float)
    yte_v = yte[config.horizon].to_numpy(dtype=float)
    ltr = (ytr_v >= config.gate_event_threshold).astype(int)
    lva = (yva_v >= config.gate_event_threshold).astype(int)
    lte = (yte_v >= config.gate_event_threshold).astype(int)
    va_used = va
    yva_used = yva
    if config.smoke:
        rng = np.random.default_rng(config.seed)
        event_idx = np.flatnonzero(ytr_v >= 4.0)
        quiet_idx = np.flatnonzero(ytr_v < 4.0)
        take_event = event_idx if len(event_idx) <= 1500 else rng.choice(event_idx, 1500, replace=False)
        take_quiet = quiet_idx if len(quiet_idx) <= 1500 else rng.choice(quiet_idx, 1500, replace=False)
        picked = np.sort(np.r_[take_event, take_quiet].astype(int))
        xtr, ltr, ytr_v = xtr[picked], ltr[picked], ytr_v[picked]
        take_val = np.linspace(0, len(xva) - 1, min(2000, len(xva)), dtype=int)
        xva, lva, yva_v = xva[take_val], lva[take_val], yva_v[take_val]
        va_used = va.iloc[take_val]
        yva_used = yva.iloc[take_val]
    models, val_probs, test_probs, histories = [], [], [], []
    rounds = 40 if config.smoke else config.gate_rounds
    for seed in config.gate_seeds:
        params = {
            'objective': 'binary',
            'metric': 'binary_logloss',
            'num_leaves': config.gate_num_leaves,
            'learning_rate': config.gate_learning_rate,
            'min_data_in_leaf': config.gate_min_data_in_leaf,
            'feature_fraction': config.gate_feature_fraction,
            'bagging_fraction': config.gate_bagging_fraction,
            'bagging_freq': 1,
            'lambda_l2': config.gate_lambda_l2,
            'seed': int(seed),
            'bagging_seed': int(seed) + 1,
            'feature_fraction_seed': int(seed) + 2,
            'num_threads': config.threads,
            'verbosity': -1,
            'force_col_wise': True,
            'deterministic': True,
        }
        dtrain = lgb.Dataset(xtr, label=ltr, free_raw_data=False)
        dval = lgb.Dataset(xva, label=lva, reference=dtrain, free_raw_data=False)
        callbacks = [lgb.early_stopping(config.gate_early_stopping, verbose=False)]
        if progress:
            callbacks.append(lgb.log_evaluation(50))
        model = lgb.train(params, dtrain, num_boost_round=rounds, valid_sets=[dval], callbacks=callbacks)
        vp = np.asarray(model.predict(xva, num_iteration=model.best_iteration), dtype=float)
        tp = np.asarray(model.predict(xte, num_iteration=model.best_iteration), dtype=float)
        name = f'gate_seed{seed}.txt'
        path = outdir / name
        tmp = path.with_suffix('.tmp')
        model.save_model(str(tmp))
        tmp.replace(path)
        best_iter = int(model.best_iteration or rounds)
        val_probs.append(vp)
        test_probs.append(tp)
        histories.append({'seed': int(seed), 'best_iteration': best_iter,
                          'best_val_logloss': float(model.best_score['valid_0']['binary_logloss'])})
        models.append({'seed': int(seed), 'file': name, 'best_iteration': best_iter})
        if progress:
            print(f'  gate seed {seed}: best_iter={best_iter} '
                  f'val_logloss={histories[-1]["best_val_logloss"]:.4f}', flush=True)
    val_gate = np.clip(np.mean(np.stack(val_probs, axis=0), axis=0), 1e-6, 1.0 - 1e-6)
    test_gate = np.clip(np.mean(np.stack(test_probs, axis=0), axis=0), 1e-6, 1.0 - 1e-6)
    return {
        'schema': SCHEMA,
        'models': models,
        'seeds': [int(s) for s in config.gate_seeds],
        'features': [str(c) for c in cols],
        'event_threshold': float(config.gate_event_threshold),
        'val_times': va_used.index.to_numpy(dtype='datetime64[ns]'),
        'val_truth': yva_used[config.horizon].to_numpy(dtype=float),
        'val_gate': val_gate,
        'test_times': te.index.to_numpy(dtype='datetime64[ns]'),
        'test_truth': yte_v,
        'test_gate': test_gate,
        'history': histories,
    }


# ---------------------------------------------------------------------------
# Alignment and artifact I/O
# ---------------------------------------------------------------------------
def _validate_predictions(times, truth, probability=None, gate=None, event_probability=None):
    t = np.asarray(times, dtype='datetime64[ns]')
    y = np.asarray(truth, dtype=float)
    if t.ndim != 1 or y.shape != t.shape or len(np.unique(t)) != len(t):
        raise ValueError('Invalid or duplicate issue times')
    if not np.isfinite(y).all() or (y < 0).any() or (y > 9).any():
        raise ValueError('Invalid Kp truth values')
    if probability is not None:
        p = normalize_mass(probability)
        if p.shape != (len(t), 28) or not np.isfinite(p).all():
            raise ValueError('Invalid 28-class probability array')
    if gate is not None:
        g = np.asarray(gate, dtype=float)
        if g.shape != t.shape or not np.isfinite(g).all() or (g < 0).any() or (g > 1).any():
            raise ValueError('Invalid gate probability array')
    if event_probability is not None:
        e = np.asarray(event_probability, dtype=float)
        if e.shape != (len(t), len(EVENT_THRESHOLDS)) or not np.isfinite(e).all():
            raise ValueError('Invalid event probability array')


def align_storm_inputs(base, expert, gate):
    """Exact-time alignment of base PMF, storm expert and causal gate.

    Inputs use a common bundle convention: ``val_times``/``val_truth`` plus
    ``val_probability`` (base/expert), optionally ``val_event_probability``
    (expert) and ``val_gate`` (gate), and likewise for ``test``.  Only the
    intersection of issue times is kept; truths must agree.
    """
    out = {}
    for split in ('val', 'test'):
        sources = {
            'base': (np.asarray(base[f'{split}_times'], dtype='datetime64[ns]'),
                     np.asarray(base[f'{split}_truth'], dtype=float),
                     np.asarray(base[f'{split}_probability'], dtype=float), None),
            'expert': (np.asarray(expert[f'{split}_times'], dtype='datetime64[ns]'),
                       np.asarray(expert[f'{split}_truth'], dtype=float),
                       np.asarray(expert[f'{split}_probability'], dtype=float),
                       np.asarray(expert[f'{split}_event_probability'], dtype=float)
                       if f'{split}_event_probability' in expert else None),
            'gate': (np.asarray(gate[f'{split}_times'], dtype='datetime64[ns]'),
                     np.asarray(gate[f'{split}_truth'], dtype=float), None,
                     None),
        }
        if f'{split}_gate' not in gate:
            raise ValueError(f'Missing {split}_gate in gate bundle')
        for name, (t, y, p, e) in sources.items():
            _validate_predictions(t, y, probability=p, event_probability=e)
        _validate_predictions(sources['gate'][0], sources['gate'][1],
                              gate=gate[f'{split}_gate'])
        common = sources['base'][0]
        for name in ('expert', 'gate'):
            common = np.intersect1d(common, sources[name][0], assume_unique=True)
        if len(common) == 0:
            raise ValueError(f'No aligned issue times for {split}')
        aligned_times = {}
        aligned_truth = None
        aligned_probability = {}
        aligned_event = None
        aligned_gate = None
        for name in ('base', 'expert', 'gate'):
            t, y, p, e = sources[name]
            matched, i_common, i_src = np.intersect1d(common, t, assume_unique=True,
                                                       return_indices=True)
            if not np.array_equal(matched, common) or not np.array_equal(i_common, np.arange(len(common))):
                raise RuntimeError(f'Alignment index inconsistency for {name} {split}')
            truth = y[i_src]
            if aligned_truth is None:
                aligned_truth = truth
            elif not np.allclose(truth, aligned_truth, rtol=0.0, atol=1e-6):
                raise ValueError(f'{split} truth mismatch between storm components')
            aligned_times[name] = t[i_src]
            if name in ('base', 'expert'):
                aligned_probability[name] = normalize_mass(p[i_src])
            if name == 'expert':
                aligned_event = e[i_src] if e is not None else None
            if name == 'gate':
                aligned_gate = np.asarray(gate[f'{split}_gate'], dtype=float)[i_src]
        out[split] = {
            'times': common,
            'truth': aligned_truth,
            'base_probability': aligned_probability['base'],
            'expert_probability': aligned_probability['expert'],
            'expert_event_probability': aligned_event,
            'gate': aligned_gate,
        }
    return out


def save_storm_predictions(path, *, splits):
    """Save final aligned storm predictions with schema and horizon checks.

    ``splits`` maps ``'val'``/``'test'`` to dicts containing ``times``,
    ``truth``, ``base_probability``, ``expert_probability``, ``gate``,
    ``gated_probability`` and ``tail_probability``.
    """
    path = Path(path)
    arrays = {'schema': np.asarray(SCHEMA), 'horizon': np.asarray(HORIZON)}
    for split, payload in splits.items():
        if split not in ('val', 'test'):
            raise ValueError(f'Unsupported split {split}')
        t = np.asarray(payload['times'], dtype='datetime64[ns]')
        y = np.asarray(payload['truth'], dtype=float)
        base = normalize_mass(payload['base_probability'])
        expert = normalize_mass(payload['expert_probability'])
        gated = normalize_mass(payload['gated_probability'])
        gate = np.asarray(payload['gate'], dtype=float)
        tails = np.asarray(payload['tail_probability'], dtype=float)
        _validate_predictions(t, y, probability=base, gate=gate)
        if expert.shape != base.shape or gated.shape != base.shape:
            raise ValueError('Probability arrays do not align')
        if tails.shape != (len(t), len(EVENT_THRESHOLDS)) or not np.isfinite(tails).all():
            raise ValueError('Invalid calibrated tail probabilities')
        if (tails < 0).any() or (tails > 1).any():
            raise ValueError('Calibrated tail probabilities outside [0, 1]')
        arrays[f'{split}_issue_time'] = t
        arrays[f'{split}_truth'] = y.astype(np.float32)
        arrays[f'{split}_base_probability'] = base.astype(np.float32)
        arrays[f'{split}_expert_probability'] = expert.astype(np.float32)
        arrays[f'{split}_gate'] = gate.astype(np.float32)
        arrays[f'{split}_gated_probability'] = gated.astype(np.float32)
        arrays[f'{split}_tail_probability'] = tails.astype(np.float32)
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def load_storm_predictions(path):
    with np.load(path, allow_pickle=False) as z:
        if 'schema' not in z.files or str(z['schema'].item()) != SCHEMA:
            raise ValueError(f'Unsupported storm artifact schema: {path}')
        if 'horizon' not in z.files or int(z['horizon'].item()) != HORIZON:
            raise ValueError(f'Unsupported storm artifact horizon: {path}')
        out = {}
        for split in ('val', 'test'):
            prefix = f'{split}_'
            payload = {
                'times': z[f'{prefix}issue_time'].astype('datetime64[ns]'),
                'truth': z[f'{prefix}truth'].astype(float),
                'base_probability': normalize_mass(z[f'{prefix}base_probability'].astype(float)),
                'expert_probability': normalize_mass(z[f'{prefix}expert_probability'].astype(float)),
                'gate': z[f'{prefix}gate'].astype(float),
                'gated_probability': normalize_mass(z[f'{prefix}gated_probability'].astype(float)),
                'tail_probability': z[f'{prefix}tail_probability'].astype(float),
            }
            _validate_predictions(payload['times'], payload['truth'],
                                  probability=payload['base_probability'], gate=payload['gate'])
            out[split] = payload
        return out


# ---------------------------------------------------------------------------
# Validation-only gate mixture, tail calibration and alert layer
# ---------------------------------------------------------------------------
def gate_mixture_probability(base_probability, expert_probability, gate,
                             alpha, activation_threshold):
    """Soft gated mixture; expert weight rises only after gate activation."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError('alpha must be in [0, 1]')
    if not (0.0 <= activation_threshold < 1.0):
        raise ValueError('activation_threshold must be in [0, 1)')
    g = np.clip(np.asarray(gate, dtype=float), 0.0, 1.0)
    if activation_threshold > 0.0:
        g_eff = np.clip((g - activation_threshold) / (1.0 - activation_threshold), 0.0, 1.0)
    else:
        g_eff = g
    weight_expert = float(alpha) * g_eff
    mixed = ((1.0 - weight_expert)[:, None] * normalize_mass(base_probability) +
             weight_expert[:, None] * normalize_mass(expert_probability))
    return normalize_mass(mixed), weight_expert


def _baseline_selection_metrics(probability, truth):
    point = tier_point(probability)
    m = tier_metrics(point, truth)
    storm = event_probability_summary(probability, truth)
    return {
        'tier_accuracy': float(m['tier_accuracy']),
        'tier_weighted_mae': float(m['tier_weighted_mae']),
        'mean_average_precision': storm['mean_average_precision'],
        'mean_brier_skill_score': storm['mean_brier_skill_score'],
    }


def fit_gate_mixture(base_probability, expert_probability, gate, truth, config: StormConfig):
    """Select ``alpha`` and activation threshold on validation only.

    Maximizes mean validation AP over G1+/G2+/G3+ subject to a small allowed
    drop in overall tier accuracy; ties prefer better mean Brier skill, higher
    tier accuracy, smaller alpha and smaller activation threshold.
    """
    y = np.asarray(truth, dtype=float)
    base_metrics = _baseline_selection_metrics(base_probability, y)
    best = None
    grid_size = 0
    feasible = 0
    for alpha in config.mixture_alphas:
        for tau in config.activation_thresholds:
            grid_size += 1
            mixed, _ = gate_mixture_probability(base_probability, expert_probability, gate, alpha, tau)
            metrics = _baseline_selection_metrics(mixed, y)
            if metrics['tier_accuracy'] < base_metrics['tier_accuracy'] - config.max_tier_drop:
                continue
            feasible += 1
            ap = metrics['mean_average_precision']
            bss = metrics['mean_brier_skill_score']
            score = (ap if ap is not None else -1.0,
                     bss if bss is not None else -1.0,
                     metrics['tier_accuracy'], -float(alpha), -float(tau))
            if best is None or score > best[0]:
                best = (score, float(alpha), float(tau), mixed, metrics)
    if best is None:
        raise RuntimeError('No feasible gate mixture candidate (mixture_alphas must include 0)')
    _, alpha, tau, mixed, metrics = best
    return {
        'alpha': alpha,
        'activation_threshold': tau,
        'base_validation': base_metrics,
        'validation_selection': metrics,
        'grid_size': int(grid_size),
        'feasible_candidates': int(feasible),
        'max_tier_drop': float(config.max_tier_drop),
        'val_gated_probability': mixed,
    }


def fit_alert_layer(val_times, val_truth, val_gated_probability, config: StormConfig):
    """Fit tail calibrators and alert thresholds on validation only."""
    y = np.asarray(val_truth, dtype=float)
    calibrators = {}
    for k in EVENT_THRESHOLDS:
        calibrators[str(k)] = fit_tail_calibrator(
            val_gated_probability, y, k, C=config.calibration_c)
    calibrated = apply_tail_calibrators(val_gated_probability, calibrators)
    alerts = {}
    for idx, k in enumerate(EVENT_THRESHOLDS):
        target = float(config.alert_precision_targets[int(k)])
        selection = select_alert_threshold(val_times, y, calibrated[:, idx], k, target)
        row = row_alert_metrics(val_times, y, calibrated[:, idx], selection['threshold'], k)
        alerts[str(k)] = {**selection, 'validation_row': row}
    return {
        'schema': SCHEMA,
        'horizon': HORIZON,
        'fit_split': 'validation',
        'calibrators': calibrators,
        'alerts': alerts,
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def _probability_metrics(probability, truth):
    p = normalize_mass(probability)
    y = np.asarray(truth, dtype=float)
    m = tier_metrics(tier_point(p), y)
    entry = {
        'tier_accuracy': float(m['tier_accuracy']),
        'tier_weighted_mae': float(m['tier_weighted_mae']),
        'kp_accuracy_0_5': float(m['kp_accuracy_0_5']),
        'kp_accuracy_0_7': float(m['kp_accuracy_0_7']),
        'kp_accuracy_1_0': float(m['kp_accuracy_1_0']),
        'kp_mae': float(m['kp_mae']),
        'crps': float(np.sum((np.cumsum(p, axis=-1)[:, :-1] -
                              (np.rint(y * 3).astype(int)[:, None] <= np.arange(27)[None, :])) ** 2,
                             axis=-1).mean() / 3.0),
        'nll': float(-np.log(np.maximum(p[np.arange(len(y)), np.rint(y * 3).astype(int)], 1e-15)).mean()),
        'storm': event_probability_summary(p, y),
        'events': m['events'],
        'high_kp': m['high_kp'],
    }
    return entry


def evaluate_storm_bundle(bundle, alert_layer=None, gate_meta=None):
    """Evaluate final aligned val/test bundles and validation-fitted alerts."""
    result = {'schema': SCHEMA, 'horizon': HORIZON, 'splits': {}}
    for split in ('val', 'test'):
        payload = bundle[split]
        times, truth = payload['times'], payload['truth']
        models = {
            'base': payload['base_probability'],
            'expert': payload['expert_probability'],
            'gated': payload['gated_probability'],
        }
        entry = {
            'samples': int(len(truth)),
            'target_bins': int(len(group_target_bins(times, truth, np.zeros(len(truth))))),
            'models': {name: _probability_metrics(p, truth) for name, p in models.items()},
        }
        if gate_meta is not None:
            gate = payload['gate']
            labels = truth >= gate_meta['event_threshold']
            brier, bss = _brier_skill(labels, gate)
            entry['gate'] = {
                'event_threshold': float(gate_meta['event_threshold']),
                'mean_gate': float(gate.mean()),
                'mean_gate_given_event': (float(gate[labels].mean()) if labels.any() else None),
                'mean_gate_given_no_event': (float(gate[~labels].mean()) if (~labels).any() else None),
                'auc': _safe_auc(labels, gate),
                'average_precision': _safe_ap(labels, gate),
                'brier': brier,
                'brier_skill_score': bss,
                'activation_rate': float((gate > gate_meta['activation_threshold']).mean()),
                'activation_threshold': float(gate_meta['activation_threshold']),
                'alpha': float(gate_meta['alpha']),
            }
        if alert_layer is not None:
            calibrated = apply_tail_calibrators(payload['gated_probability'], alert_layer['calibrators'])
            # Validate that stored tails equal the validation-fitted transform.
            if not np.allclose(calibrated, payload['tail_probability'], rtol=0, atol=1e-5):
                raise ValueError(f'Calibrated tail mismatch on {split}')
            alert_out = {}
            for idx, k in enumerate(EVENT_THRESHOLDS):
                spec = alert_layer['alerts'][str(k)]
                threshold = spec['threshold']
                y_event = truth >= k
                brier, bss = _brier_skill(y_event, calibrated[:, idx])
                alert_out[str(k)] = {
                    'threshold': threshold,
                    'target_precision': spec['target_precision'],
                    'target_met_on_validation': spec['target_met'],
                    'calibrated_probability': {
                        'observed_rate': float(y_event.mean()),
                        'mean_probability': float(calibrated[:, idx].mean()),
                        'mean_probability_given_event': (float(calibrated[y_event, idx].mean())
                                                         if y_event.any() else None),
                        'mean_probability_given_no_event': (float(calibrated[~y_event, idx].mean())
                                                            if (~y_event).any() else None),
                        'brier': brier,
                        'brier_skill_score': bss,
                        'auc': _safe_auc(y_event, calibrated[:, idx]),
                        'average_precision': _safe_ap(y_event, calibrated[:, idx]),
                    },
                    'row': row_alert_metrics(times, truth, calibrated[:, idx], threshold, k),
                    'bin': bin_alert_metrics(times, truth, calibrated[:, idx], threshold, k),
                }
            entry['alerts'] = alert_out
            entry['tail_calibration'] = {
                str(k): {
                    'slope': alert_layer['calibrators'][str(k)]['slope'],
                    'intercept': alert_layer['calibrators'][str(k)]['intercept'],
                    'identity': alert_layer['calibrators'][str(k)]['identity'],
                } for k in EVENT_THRESHOLDS
            }
        result['splits'][split] = entry
    return result
