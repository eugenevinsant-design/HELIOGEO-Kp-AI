"""Tiered-tolerance 6-hour-horizon Kp model.

The model targets the 3-hour Kp bin containing ``issue_time + 6h``.  Unlike a
single global tolerance, the acceptable error depends on the observed Kp tier:

    0 <= Kp < 4   -> +/- 1.0
    4 <= Kp < 6   -> +/- 0.7
    6 <= Kp <= 9  -> +/- 0.5

The training objective therefore combines a tier-mass loss (maximise the
probability mass inside the tier tolerance), an excess-distance penalty, an
asymmetric point loss that penalises under-prediction of storm peaks, and
auxiliary G1/G2/G3 event heads.  LightGBM is trained as a boosted bagging
ensemble; the transformer is trained for several epochs with several seeds and
bagged by averaging its probabilities.  All calibration, early stopping and
model selection use validation 2023 only.

This module is deliberately self-contained for the 6h live experiment; it does not
modify or overwrite the existing v2/ensemble/horizon-best artifacts.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from swxlib.dataset import load_hourly_frame, hourly_grid
from swxlib.distributional_lgbm import make_features
from swxlib.point_decision import optimal_point
from swxlib.probability import apply_temperature, normalize_mass
from swx_transformer.config import Config as DataConfig
from swx_transformer.data import FeatureScaler, StormDataset, context_quality, split_bounds
from swx_transformer.models import PositionalEncoding

SCHEMA = 'tiered_6h_live_v2'
HORIZON = 6
KP_GRID = np.arange(28, dtype=float) / 3.0
EVENT_THRESHOLDS = (5.0, 6.0, 7.0, 8.0)
EVENT_CLASS_STARTS = (15, 18, 21, 24)
TIER_EDGES = (4.0, 6.0)
TIER_TOLS = (1.0, 0.7, 0.5)
TIER_NAMES = ('quiet', 'active', 'storm')
# Truth is persisted as float32 in bundles/caches; on the 1/3 Kp grid a
# boundary error of exactly 1.0 can round to 1.00000008.  A small epsilon keeps
# boundary tolerances inclusive without changing any non-boundary decision.
TOL_EPS = 1e-5


# ---------------------------------------------------------------------------
# Tier semantics and metrics
# ---------------------------------------------------------------------------
def tier_tolerance(values):
    """Tolerance in Kp units for each true/predicted Kp value."""
    values = np.asarray(values, dtype=float)
    return np.where(values < TIER_EDGES[0], TIER_TOLS[0],
                    np.where(values < TIER_EDGES[1], TIER_TOLS[1], TIER_TOLS[2]))


def tier_index(values):
    values = np.asarray(values, dtype=float)
    return np.where(values < TIER_EDGES[0], 0, np.where(values < TIER_EDGES[1], 1, 2)).astype(int)


def tier_radius_classes(values):
    """Number of Kp thirds included by the tier tolerance."""
    values = np.asarray(values, dtype=float)
    tol = tier_tolerance(values)
    return np.floor(tol * 3.0 + 1e-9).astype(int)


_TIER_POINT_MASK = None


def _tier_point_mask():
    global _TIER_POINT_MASK
    if _TIER_POINT_MASK is None:
        idx = np.arange(28)
        # Rows are candidates a, columns are true Kp values y.  The tolerance
        # is defined by the true Kp tier: |a - y| <= tol(y).  Averaging over
        # the predicted distribution therefore gives the exact probability of
        # a successful point forecast for every candidate a.
        tol_true = tier_tolerance(idx / 3.0)[None, :]
        _TIER_POINT_MASK = (np.abs(idx[:, None] - idx[None, :]) / 3.0) <= (tol_true + 1e-9)
    return _TIER_POINT_MASK


def tier_point(probability):
    """Bayes point rule for the asymmetric tiered tolerance metric.

    For every candidate value ``a`` compute
    ``P(|a - Kp| <= tol(Kp))`` under the predicted PMF and return the
    maximiser.  This is the exact plug-in rule for tier accuracy and requires
    no tuning on validation or test data.
    """
    p = normalize_mass(probability)
    mask = _tier_point_mask()
    mass = p @ mask.T
    return KP_GRID[np.argmax(mass, axis=-1)]


def _safe_ratio(num, den):
    return float(num) / float(den) if den else None


def tier_metrics(prediction, truth, *, prefix=''):
    """Point metrics for the tiered task plus storm-peak diagnostics."""
    prediction = np.asarray(prediction, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if prediction.shape != truth.shape or not np.isfinite(prediction).all() or not np.isfinite(truth).all():
        raise ValueError('Invalid point metric inputs')
    err = np.abs(prediction - truth)
    tol = tier_tolerance(truth)
    out = {
        'samples': int(len(truth)),
        'tier_accuracy': float((err <= tol + TOL_EPS).mean()),
        'tier_weighted_mae': float((err / tol).mean()),
        'kp_mae': float(err.mean()),
        'kp_rmse': float(np.sqrt(np.square(prediction - truth).mean())),
        'kp_bias': float((prediction - truth).mean()),
        'kp_accuracy_0_5': float((err <= 0.5 + TOL_EPS).mean()),
        'kp_accuracy_0_7': float((err <= 0.7 + TOL_EPS).mean()),
        'kp_accuracy_1_0': float((err <= 1.0 + TOL_EPS).mean()),
        'kp_accuracy_1_5': float((err <= 1.5 + TOL_EPS).mean()),
        'by_tier': {},
        'high_kp': {},
        'events': {},
    }
    for i, name in enumerate(TIER_NAMES):
        m = tier_index(truth) == i
        if m.any():
            e = err[m]
            out['by_tier'][name] = {
                'samples': int(m.sum()),
                'tier_accuracy': float((e <= tier_tolerance(truth[m]) + TOL_EPS).mean()),
                'kp_accuracy_0_5': float((e <= 0.5 + TOL_EPS).mean()),
                'kp_mae': float(e.mean()),
                'kp_bias': float((prediction[m] - truth[m]).mean()),
            }
    for level in (4, 5, 6, 7):
        m = truth >= level
        if m.any():
            e = err[m]
            out['high_kp'][f'ge{level}'] = {
                'samples': int(m.sum()),
                'tier_accuracy': float((e <= tier_tolerance(truth[m]) + TOL_EPS).mean()),
                'kp_accuracy_0_5': float((e <= 0.5 + TOL_EPS).mean()),
                'kp_mae': float(e.mean()),
                'kp_bias': float((prediction[m] - truth[m]).mean()),
                'underprediction_rate': float((prediction[m] < truth[m] - 0.5 + TOL_EPS).mean()),
                'peak_underbias': float(np.maximum(truth[m] - prediction[m], 0.0).mean()),
            }
    for level in (5, 7):
        y = truth >= level
        p = prediction >= level
        tp = int((y & p).sum())
        fp = int((~y & p).sum())
        fn = int((y & ~p).sum())
        tn = int((~y & ~p).sum())
        recall = _safe_ratio(tp, tp + fn)
        precision = _safe_ratio(tp, tp + fp)
        out['events'][f'ge{level}'] = {
            'positives': int(y.sum()),
            'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'recall': recall,
            'precision': precision,
            'false_alarm_ratio': _safe_ratio(fp, tp + fp),
            'f1': _safe_ratio(2 * tp, 2 * tp + fp + fn),
            'tss': None if recall is None or tn + fp == 0 else float(recall - fp / (fp + tn)),
        }
    if prefix:
        return {f'{prefix}_{k}': v for k, v in out.items()}
    return out


def point_from_distribution(probability, rule='tier'):
    probability = normalize_mass(probability)
    if rule == 'tier':
        return tier_point(probability)
    if rule == 'standard':
        return optimal_point(probability)[0]
    if rule == 'mean':
        return probability @ KP_GRID
    if rule == 'median':
        return KP_GRID[(probability.cumsum(axis=-1) < 0.5).sum(axis=-1).clip(0, 27)]
    raise ValueError(f'Unknown point rule: {rule}')


# ---------------------------------------------------------------------------
# Torch losses
# ---------------------------------------------------------------------------
def tier_loss_torch(logits, truth, *, sample_weight=None, under_weight=1.8, excess_weight=0.15):
    """Differentiable tier-mass + excess-distance loss.

    ``-log P(|Kp - truth| <= tol(truth))`` directly rewards probability mass
    inside the tier tolerance.  The expected excess distance outside the
    tolerance is added, with extra weight for under-predicting storm peaks.
    """
    logits = logits.float()
    truth = truth.float().reshape(-1)
    n = len(truth)
    if n == 0:
        raise ValueError('Empty tier-loss batch')
    k = torch.round(truth * 3).long().clamp(0, 27)
    tol = torch.where(truth < TIER_EDGES[0], torch.tensor(TIER_TOLS[0], device=truth.device),
                      torch.where(truth < TIER_EDGES[1], torch.tensor(TIER_TOLS[1], device=truth.device),
                                  torch.tensor(TIER_TOLS[2], device=truth.device)))
    idx = torch.arange(28, device=truth.device)
    dist = (idx[None, :] - k[:, None]).abs().float() / 3.0
    inside = dist <= (tol[:, None] + 1e-9)
    logp = F.log_softmax(logits, dim=-1)
    log_mass = torch.logsumexp(logp.masked_fill(~inside, float('-inf')), dim=-1)
    mass_loss = -log_mass
    excess = torch.clamp(dist - tol[:, None], min=0.0)
    under = (idx[None, :] < k[:, None]) & (truth[:, None] >= 5.0)
    excess = excess * torch.where(under, torch.tensor(float(under_weight), device=truth.device), 1.0)
    p = logp.exp()
    expected_excess = (p * excess).sum(dim=-1)
    loss = mass_loss + float(excess_weight) * expected_excess
    if sample_weight is not None:
        loss = loss * sample_weight.float().reshape(-1)
    return loss.mean()


def crps_torch(logits, truth):
    p = F.softmax(logits.float(), dim=-1)
    cdf = p.cumsum(dim=-1)[..., :-1]
    k = torch.round(truth.float().reshape(-1) * 3).long().clamp(0, 27)
    actual = (k[:, None] <= torch.arange(27, device=logits.device)[None, :]).float()
    return ((cdf - actual) ** 2).mean()


def tier_sample_weights(truth, *, active=1.8, storm=3.5, severe=5.0):
    y = np.asarray(truth, dtype=float)
    w = np.ones_like(y, dtype=float)
    w[(y >= 4.0) & (y < 6.0)] = active
    w[y >= 6.0] = storm
    w[y >= 7.0] = severe
    return w


# ---------------------------------------------------------------------------
# Configuration and data
# ---------------------------------------------------------------------------
@dataclass
class TieredConfig:
    data_dir: str = 'data'
    years_train: list[int] = field(default_factory=lambda: list(range(1995, 2023)))
    years_val: list[int] = field(default_factory=lambda: [2023])
    years_test: list[int] = field(default_factory=lambda: [2024, 2025])
    context_length: int = 72
    horizon: int = HORIZON
    observation_lag_hours: int = 1
    kp_publication_delay_hours: int = 1
    issue_phase_features: bool = False
    min_wind_coverage: float = 0.5
    max_wind_age_hours: int = 6
    max_kp_age_hours_since_close: float = 12.0
    d_model: int = 128
    nhead: int = 8
    num_encoder_layers: int = 3
    dim_feedforward: int = 256
    dropout: float = 0.15
    input_dropout: float = 0.0
    input_noise: float = 0.0
    label_smoothing: float = 0.0
    activation: str = 'gelu'
    nll_weight: float = 1.0
    tier_weight: float = 1.0
    crps_weight: float = 0.10
    point_weight: float = 0.40
    wrong_weight: float = 1.0
    event_weight: float = 0.10
    under_weight: float = 1.8
    excess_weight: float = 0.15
    active_weight: float = 1.8
    storm_weight: float = 3.5
    severe_weight: float = 5.0
    batch_size: int = 64
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    epochs: int = 10
    patience: int = 6
    max_grad_norm: float = 1.0
    transformer_seeds: tuple[int, ...] = (42, 142, 242)
    lgbm_seeds: tuple[int, ...] = (42, 142, 242)
    lgbm_objectives: tuple[str, ...] = ('tier', 'weighted')
    lgbm_rounds: int = 320
    lgbm_early_stopping: int = 30
    lgbm_learning_rate: float = 0.04
    lgbm_num_leaves: int = 31
    lgbm_min_data_in_leaf: int = 30
    lgbm_feature_fraction: float = 0.80
    lgbm_bagging_fraction: float = 0.80
    lgbm_lambda_l2: float = 1.0
    event_lgbm_rounds: int = 450
    event_lgbm_early_stopping: int = 50
    event_lgbm_learning_rate: float = 0.03
    event_lgbm_num_leaves: int = 63
    event_lgbm_min_data_in_leaf: int = 100
    event_lgbm_feature_fraction: float = 0.70
    event_lgbm_bagging_fraction: float = 0.80
    event_lgbm_lambda_l2: float = 5.0
    event_lgbm_seeds: tuple[int, ...] = (42, 142, 242)
    event_pos_weights: tuple[float, ...] = (6.0, 10.0, 15.0, 20.0)
    tail_blend_alphas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    tail_blend_crps_slack: float = 0.08
    threads: int = 4
    seed: int = 42
    device: str = 'cuda'
    num_workers: int = 0
    output_dir: str = 'models/tiered_6h_v2'
    smoke: bool = False

    def __post_init__(self):
        if (self.context_length < 2 or self.nhead < 1 or self.d_model < 2 or
                self.d_model % self.nhead or self.d_model % 2):
            raise ValueError('Invalid transformer dimensions')
        if self.horizon != HORIZON:
            raise ValueError(f'This module is fixed to the {HORIZON}-hour horizon')
        if self.epochs < 1 or self.patience < 1:
            raise ValueError('Invalid training schedule')
        if self.batch_size < 1 or self.threads < 1 or self.lgbm_rounds < 1:
            raise ValueError('Invalid training configuration')
        if not (0.0 <= self.dropout < 1.0 and 0.0 <= self.input_dropout < 1.0):
            raise ValueError('Invalid dropout')
        if self.input_noise < 0.0 or self.weight_decay < 0.0:
            raise ValueError('Invalid regularization')
        if self.max_kp_age_hours_since_close <= 0:
            raise ValueError('max_kp_age_hours_since_close must be positive')
        if not (0.0 <= self.label_smoothing < 1.0):
            raise ValueError('Invalid label_smoothing')
        if not self.transformer_seeds or not self.lgbm_seeds:
            raise ValueError('At least one seed is required for each model family')
        self.transformer_seeds = tuple(int(x) for x in self.transformer_seeds)
        self.lgbm_seeds = tuple(int(x) for x in self.lgbm_seeds)
        self.lgbm_objectives = tuple(str(x) for x in self.lgbm_objectives)
        if any(x not in ('tier', 'weighted') for x in self.lgbm_objectives) or not self.lgbm_objectives:
            raise ValueError('lgbm_objectives must be a non-empty subset of tier/weighted')
        if not self.event_lgbm_seeds:
            raise ValueError('At least one event seed is required')
        self.event_lgbm_seeds = tuple(int(x) for x in self.event_lgbm_seeds)
        self.event_pos_weights = tuple(float(x) for x in self.event_pos_weights)
        if len(self.event_pos_weights) != len(EVENT_THRESHOLDS) or any(x <= 0 for x in self.event_pos_weights):
            raise ValueError('event_pos_weights must match EVENT_THRESHOLDS and be positive')
        self.event_lgbm_rounds = int(self.event_lgbm_rounds)
        self.event_lgbm_early_stopping = int(self.event_lgbm_early_stopping)
        if self.event_lgbm_rounds < 1 or self.event_lgbm_early_stopping < 1:
            raise ValueError('Invalid event LGBM schedule')
        self.tail_blend_alphas = tuple(float(x) for x in self.tail_blend_alphas)
        if not self.tail_blend_alphas or any(not (0.0 <= x <= 1.0) for x in self.tail_blend_alphas):
            raise ValueError('tail_blend_alphas must be in [0, 1]')
        if self.tail_blend_crps_slack < 0:
            raise ValueError('Invalid tail_blend_crps_slack')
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


def data_config(config: TieredConfig) -> DataConfig:
    return DataConfig(
        data_dir=config.data_dir,
        years_train=list(config.years_train),
        years_val=list(config.years_val),
        years_test=list(config.years_test),
        context_length=config.context_length,
        prediction_horizons=(config.horizon,),
        observation_lag_hours=config.observation_lag_hours,
        kp_publication_delay_hours=config.kp_publication_delay_hours,
        issue_phase_features=config.issue_phase_features,
        min_wind_coverage=config.min_wind_coverage,
        max_wind_age_hours=config.max_wind_age_hours,
        d_model=config.d_model,
        nhead=config.nhead,
        num_encoder_layers=config.num_encoder_layers,
        dim_feedforward=config.dim_feedforward,
        dropout=config.dropout,
        activation=config.activation,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        epochs=config.epochs,
        patience=config.patience,
        max_grad_norm=config.max_grad_norm,
        seed=config.seed,
        device=config.device,
        num_workers=config.num_workers,
        output_dir=config.output_dir,
        smoke=config.smoke,
    )


def prepare_data(config: TieredConfig, raw=None):
    """Build tabular and sequence datasets from one causal raw archive."""
    dcfg = data_config(config)
    if raw is None:
        raw = load_hourly_frame(config.years_train + config.years_val + config.years_test,
                                data_dir=config.data_dir, strict=True)
    raw = hourly_grid(raw)
    features = make_features(raw, dcfg)
    bounds = split_bounds(dcfg)
    train_start, train_end = bounds['train']
    train_features = features.loc[(features.index >= train_start) & (features.index < train_end)]
    scaler = FeatureScaler.fit(train_features)
    values = scaler.transform(features)
    datasets = {name: StormDataset(raw, features, values, scaler, dcfg, name, bounds[name])
                for name in ('train', 'val', 'test')}
    # Build the tabular split from the exact same causal issue positions as
    # the sequence datasets so LGBM and transformer rows align by construction.
    target = raw['kp'].where(raw['kp'].between(0.0, 9.0)).shift(-config.horizon)
    parts = {}
    for name, dataset in datasets.items():
        positions = dataset.issue_positions
        parts[name] = (
            features.iloc[positions],
            target.iloc[positions].rename(config.horizon).to_frame(),
        )
    return {
        'raw': raw,
        'data_config': dcfg,
        'features': features,
        'scaler': scaler,
        'values': values,
        'parts': parts,
        'datasets': datasets,
        'bounds': bounds,
    }


# ---------------------------------------------------------------------------
# LightGBM bagging with a tier-aware objective
# ---------------------------------------------------------------------------
def _softmax_np(z):
    z = np.asarray(z, dtype=float)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _tier_masks_np(labels):
    labels = np.asarray(labels, dtype=int)
    idx = np.arange(28)
    tol = tier_tolerance(labels / 3.0)
    dist = np.abs(idx[None, :] - labels[:, None]) / 3.0
    inside = dist <= tol[:, None] + 1e-9
    under = (idx[None, :] < labels[:, None]) & (labels[:, None] >= 15)
    return labels, tol, dist, inside, under


def tier_objective(preds, dataset):
    """LightGBM custom multiclass objective for the tier metric."""
    labels = np.asarray(dataset.get_label(), dtype=int)
    n = len(labels)
    z = np.asarray(preds, dtype=float).reshape(n, 28)
    p = _softmax_np(z)
    labels, tol, dist, inside, under = _tier_masks_np(labels)
    mass = np.clip((p * inside).sum(axis=1), 1e-9, 1.0)
    # d(-log mass)/dz = p * (1 - inside / mass).  The +p term is required
    # because the softmax is normalised; dropping it gives a biased gradient.
    grad = p * (1.0 - inside / mass[:, None])
    excess = np.maximum(dist - tol[:, None], 0.0)
    excess = excess * np.where(under, 1.8, 1.0)
    expected = (p * excess).sum(axis=1)
    grad += 0.15 * p * (excess - expected[:, None])
    # Diagonal Gauss-Newton approximation of the softmax Hessian.
    hess = 2.0 * p * (1.0 - p)
    hess = np.maximum(hess, 1e-6)
    weight = np.asarray(dataset.get_weight(), dtype=float).reshape(-1)
    if len(weight) == n and np.isfinite(weight).all():
        grad *= weight[:, None]
        hess *= weight[:, None]
    # LightGBM 4.7 expects 2-D (rows x classes) gradients for custom multiclass
    # objectives; returning flattened arrays is silently misinterpreted.
    return grad, hess


def tier_eval(preds, dataset, *, raw_scores=True):
    """LightGBM validation metric.

    A custom objective receives raw margins in ``feval`` (softmax needed),
    while the built-in multiclass objective receives already-softmaxed
    probabilities (must not be softmaxed twice).
    """
    labels = np.asarray(dataset.get_label(), dtype=int)
    n = len(labels)
    z = np.asarray(preds, dtype=float).reshape(n, 28)
    p = _softmax_np(z) if raw_scores else normalize_mass(z)
    point = tier_point(p)
    truth = labels / 3.0
    acc = float((np.abs(point - truth) <= tier_tolerance(truth) + TOL_EPS).mean())
    return 'tier_accuracy', acc, True


def _lgbm_dataset(features, labels, weight, reference=None):
    import lightgbm as lgb
    return lgb.Dataset(features, label=labels, weight=weight, reference=reference,
                       feature_name=[str(c) for c in features.columns] if hasattr(features, 'columns') else None)


def _best_iteration(model):
    best = getattr(model, 'best_iteration', 0) or 0
    return int(best) if best > 0 else None


def predict_lgbm_probability(model, features, objective):
    """Return class probabilities for standard or custom-objective Boosters."""
    raw = np.asarray(model.predict(features, num_iteration=_best_iteration(model)), dtype=float)
    if raw.ndim != 2 or raw.shape[1] != 28:
        raise ValueError('LightGBM booster must return 28-class scores')
    # Standard multiclass Booster.predict already applies softmax; a custom
    # objective returns raw margins, so softmax is applied explicitly here.
    return _softmax_np(raw) if objective == 'tier' else normalize_mass(raw)


def train_lgbm_bag(config: TieredConfig, data, outdir=None, objective='weighted', progress=True):
    """Train a boosted, bagged LightGBM ensemble for the 6h tier target."""
    import lightgbm as lgb
    outdir = Path(outdir or Path(config.output_dir) / 'lgbm')
    outdir.mkdir(parents=True, exist_ok=True)
    tr, ytr = data['parts']['train']
    va, yva = data['parts']['val']
    te, yte = data['parts']['test']
    cols = [c for c in tr.columns if tr[c].notna().any()]
    xtr = tr[cols].to_numpy(dtype=np.float32)
    xva = va[cols].to_numpy(dtype=np.float32)
    xte = te[cols].to_numpy(dtype=np.float32)
    labels_tr = np.rint(ytr[config.horizon].to_numpy(dtype=float) * 3).astype(int)
    labels_va = np.rint(yva[config.horizon].to_numpy(dtype=float) * 3).astype(int)
    labels_te = np.rint(yte[config.horizon].to_numpy(dtype=float) * 3).astype(int)
    wtr = tier_sample_weights(ytr[config.horizon].to_numpy(dtype=float), active=config.active_weight,
                              storm=config.storm_weight, severe=config.severe_weight)
    wva = tier_sample_weights(yva[config.horizon].to_numpy(dtype=float), active=config.active_weight,
                              storm=config.storm_weight, severe=config.severe_weight)
    va_used = va
    yva_used = yva
    if config.smoke:
        take = np.linspace(0, len(xtr) - 1, min(3000, len(xtr)), dtype=int)
        xtr, labels_tr, wtr = xtr[take], labels_tr[take], wtr[take]
        take = np.linspace(0, len(xva) - 1, min(600, len(xva)), dtype=int)
        xva, labels_va, wva = xva[take], labels_va[take], wva[take]
        va_used = va.iloc[take]
        yva_used = yva.iloc[take]
    dtrain = _lgbm_dataset(xtr, labels_tr, wtr)
    dval = _lgbm_dataset(xva, labels_va, wva, reference=dtrain)
    models, val_probs, test_probs, histories = [], [], [], []
    for seed in config.lgbm_seeds:
        params = {
            'objective': tier_objective if objective == 'tier' else 'multiclass',
            'num_class': 28,
            'metric': 'None',
            'num_leaves': config.lgbm_num_leaves,
            'learning_rate': config.lgbm_learning_rate,
            'min_data_in_leaf': config.lgbm_min_data_in_leaf,
            'feature_fraction': config.lgbm_feature_fraction,
            'bagging_fraction': config.lgbm_bagging_fraction,
            'bagging_freq': 1,
            'lambda_l2': config.lgbm_lambda_l2,
            'seed': int(seed),
            'bagging_seed': int(seed) + 1,
            'feature_fraction_seed': int(seed) + 2,
            'num_threads': config.threads,
            'verbosity': -1,
            'force_col_wise': True,
            'deterministic': True,
        }
        rounds = 40 if config.smoke else config.lgbm_rounds
        callbacks = [lgb.early_stopping(config.lgbm_early_stopping, verbose=False)]
        if progress:
            callbacks.append(lgb.log_evaluation(50))

        def feval_tier(preds, dataset):
            labels = np.asarray(dataset.get_label(), dtype=int)
            n = len(labels)
            z = np.asarray(preds, dtype=float).reshape(n, 28)
            p = _softmax_np(z) if objective == 'tier' else normalize_mass(z)
            point = tier_point(p)
            truth = labels / 3.0
            acc = float((np.abs(point - truth) <= tier_tolerance(truth) + TOL_EPS).mean())
            nll = float(-np.log(np.maximum(
                p[np.arange(n), labels.clip(0, 27)], 1e-15)).mean())
            if objective == 'tier':
                return [('tier_accuracy', acc, True), ('tier_nll', nll, False)]
            return [('tier_accuracy', acc, True), ('tier_nll', nll, False)]

        if objective == 'tier':
            params['metric'] = 'None'
        else:
            params['metric'] = 'multi_logloss'
        model = lgb.train(params, dtrain, num_boost_round=rounds, valid_sets=[dval],
                          feval=feval_tier, callbacks=callbacks)
        vp = predict_lgbm_probability(model, xva, objective)
        tp = predict_lgbm_probability(model, xte, objective)
        name = f'lgbm_{objective}_seed{seed}.txt'
        path = outdir / name
        tmp = path.with_suffix('.tmp')
        model.save_model(str(tmp))
        tmp.replace(path)
        best_iter = _best_iteration(model)
        models.append({'seed': int(seed), 'file': name, 'best_iteration': best_iter})
        val_probs.append(vp)
        test_probs.append(tp)
        best_val = model.best_score.get('valid_0', {})
        histories.append({'seed': int(seed), 'best_iteration': best_iter,
                          'best_score': float(best_val.get('tier_accuracy', 0.0)),
                          'best_nll': float(best_val.get('tier_nll', best_val.get('multi_logloss', float('nan'))))})
        if progress:
            print(f'  LGBM seed {seed}: best_iter={best_iter} val_tier={histories[-1]["best_score"]:.4f}', flush=True)
    val_prob = normalize_mass(np.mean(np.stack(val_probs, axis=0), axis=0))
    test_prob = normalize_mass(np.mean(np.stack(test_probs, axis=0), axis=0))
    result = {
        'objective': objective,
        'models': models,
        'seeds': [int(s) for s in config.lgbm_seeds],
        'features': [str(c) for c in cols],
        'val_probability': val_prob,
        'test_probability': test_prob,
        'val_truth': yva_used[config.horizon].to_numpy(dtype=float),
        'test_truth': yte[config.horizon].to_numpy(dtype=float),
        'val_times': va_used.index.to_numpy(dtype='datetime64[ns]'),
        'test_times': te.index.to_numpy(dtype='datetime64[ns]'),
        'history': histories,
    }
    return result


# ---------------------------------------------------------------------------
# v2 calibration, event specialists and tail-aware PMF reconstruction
# ---------------------------------------------------------------------------
def _clip_prob(p):
    return np.clip(np.asarray(p, dtype=float), 1e-5, 1.0 - 1e-5)


def _logit_prob(p):
    return logit(_clip_prob(p))


def tail_probability_rows(probability, threshold):
    start = max(0, min(28, int(math.ceil(float(threshold) * 3.0 - 1e-9))))
    p = normalize_mass(probability)
    return p[:, start:].sum(axis=1)


def crps_rows(probability, truth):
    p = normalize_mass(probability)
    k = np.rint(np.asarray(truth, dtype=float) * 3).astype(int).clip(0, 27)
    cdf = np.cumsum(p, axis=1)[:, :-1]
    actual = (k[:, None] <= np.arange(27)[None, :]).astype(float)
    return float(np.sum((cdf - actual) ** 2, axis=-1).mean() / 3.0)


def nll_rows(probability, truth):
    p = normalize_mass(probability)
    k = np.rint(np.asarray(truth, dtype=float) * 3).astype(int).clip(0, 27)
    return float(-np.log(np.maximum(p[np.arange(len(p)), k], 1e-15)).mean())


def target_bin_summary(issue_times, truth, score, threshold=5.0):
    """Target-bin max-score aggregation used by the formal TASK_SPEC protocol."""
    issue = pd.DatetimeIndex(np.asarray(issue_times, dtype='datetime64[ns]'))
    y = np.asarray(truth, dtype=float)
    s = np.asarray(score, dtype=float)
    bins = (issue + pd.Timedelta(hours=HORIZON)).floor('3h')
    frame = pd.DataFrame({'target_bin': bins, 'truth': y, 'score': s})
    grouped = frame.groupby('target_bin', sort=True).agg(
        truth=('truth', 'first'), truth_min=('truth', 'min'),
        truth_max=('truth', 'max'), score=('score', 'max'))
    if ((grouped['truth_max'] - grouped['truth_min']) > 1e-5).any():
        raise ValueError('Truth is not constant within a 3-hour target bin')
    labels = (grouped['truth'].to_numpy(dtype=float) >= float(threshold)).astype(int)
    values = grouped['score'].to_numpy(dtype=float)
    ap = float(average_precision_score(labels, values)) if 0 < labels.sum() < len(labels) else None
    auc = float(roc_auc_score(labels, values)) if 0 < labels.sum() < len(labels) else None
    return {
        'bins': int(len(grouped)),
        'positives': int(labels.sum()),
        'prevalence': float(labels.mean()) if len(labels) else None,
        'ap': ap,
        'auc': auc,
        'mean_score': float(values.mean()) if len(values) else None,
    }


def fit_temperature_nll(mass, truth, bounds=(0.1, 6.0)) -> float:
    """Validation-only proper-scoring temperature minimising row-level NLL."""
    p = normalize_mass(mass)
    k = np.rint(np.asarray(truth, dtype=float) * 3).astype(int).clip(0, 27)
    idx = np.arange(len(p))

    def objective(log_t):
        q = apply_temperature(p, float(np.exp(log_t)))
        return float(-np.log(np.maximum(q[idx, k], 1e-15)).mean())

    res = minimize_scalar(objective, bounds=(math.log(bounds[0]), math.log(bounds[1])),
                          method='bounded', options={'xatol': 1e-4})
    return float(np.exp(res.x))


def monotone_tails(tails):
    q = np.clip(np.asarray(tails, dtype=float), 1e-7, 1.0 - 1e-7)
    return np.minimum.accumulate(q, axis=1)


def reconstruct_pmf_from_tails(pmf, tails):
    """Rescale PMF interval masses so cumulative tails equal calibrated q5..q8.

    Interval shape within each Kp band is preserved.  Inputs/outputs are valid
    normalised PMFs on the 28-point Kp grid.
    """
    p = normalize_mass(pmf)
    q = monotone_tails(tails)
    starts = [0, *EVENT_CLASS_STARTS, p.shape[1]]
    q_ext = np.concatenate([np.ones((len(p), 1)), q, np.zeros((len(p), 1))], axis=1)
    out = np.zeros_like(p, dtype=float)
    for i in range(len(starts) - 1):
        lo, hi = starts[i], starts[i + 1]
        mass = q_ext[:, i] - q_ext[:, i + 1]
        raw = p[:, lo:hi]
        raw_sum = raw.sum(axis=1, keepdims=True)
        uniform = np.full_like(raw, 1.0 / max(1, hi - lo))
        shape = np.where(raw_sum > 1e-12, raw / np.maximum(raw_sum, 1e-12), uniform)
        out[:, lo:hi] = mass[:, None] * shape
    out = np.maximum(out, 1e-12)
    return normalize_mass(out)


def train_event_lgbm_bag(config: TieredConfig, data, threshold: float,
                         outdir=None, progress=True):
    """Bagged binary LightGBM specialist for P(Kp >= threshold)."""
    import lightgbm as lgb
    outdir = Path(outdir or config.output_dir)
    subdir = outdir / 'event_lgbm' / f'ge{int(threshold)}'
    subdir.mkdir(parents=True, exist_ok=True)
    tr, ytr = data['parts']['train']
    va, yva = data['parts']['val']
    te, yte = data['parts']['test']
    cols = [str(c) for c in tr.columns if tr[c].notna().any()]
    xtr = tr[cols].to_numpy(dtype=np.float32)
    xva = va[cols].to_numpy(dtype=np.float32)
    xte = te[cols].to_numpy(dtype=np.float32)
    ytr_v = ytr[config.horizon].to_numpy(dtype=float)
    yva_v = yva[config.horizon].to_numpy(dtype=float)
    yte_v = yte[config.horizon].to_numpy(dtype=float)
    btr = (ytr_v >= float(threshold)).astype(float)
    bva = (yva_v >= float(threshold)).astype(float)
    idx = list(EVENT_THRESHOLDS).index(float(threshold))
    pos_weight = float(config.event_pos_weights[idx])
    wtr = np.where(btr > 0.5, pos_weight, 1.0)
    yva_used, yte_used = yva_v, yte_v
    va_used_index = va.index
    te_used_index = te.index
    if config.smoke:
        # Subsample only the training rows; validation/test predictions stay
        # on the complete split so alignment with the ensemble is exact.
        take = np.linspace(0, len(xtr) - 1, min(3000, len(xtr)), dtype=int)
        xtr, btr, wtr = xtr[take], btr[take], wtr[take]
    dtrain = lgb.Dataset(xtr, label=btr, weight=wtr,
                         feature_name=cols)
    dval = lgb.Dataset(xva, label=bva, reference=dtrain)
    val_probs, test_probs, models, histories = [], [], [], []
    for seed in config.event_lgbm_seeds:
        params = {
            'objective': 'binary',
            'metric': 'auc',
            'num_leaves': int(config.event_lgbm_num_leaves),
            'learning_rate': float(config.event_lgbm_learning_rate),
            'min_data_in_leaf': int(config.event_lgbm_min_data_in_leaf),
            'feature_fraction': float(config.event_lgbm_feature_fraction),
            'bagging_fraction': float(config.event_lgbm_bagging_fraction),
            'bagging_freq': 1,
            'lambda_l2': float(config.event_lgbm_lambda_l2),
            'seed': int(seed),
            'bagging_seed': int(seed) + 1,
            'feature_fraction_seed': int(seed) + 2,
            'num_threads': int(config.threads),
            'verbosity': -1,
            'force_col_wise': True,
            'deterministic': True,
        }
        rounds = 40 if config.smoke else int(config.event_lgbm_rounds)
        model = lgb.train(
            params, dtrain, num_boost_round=rounds, valid_sets=[dval],
            callbacks=[lgb.early_stopping(int(config.event_lgbm_early_stopping), verbose=False)])
        pv = np.asarray(model.predict(xva, num_iteration=_best_iteration(model)), dtype=float)
        pt = np.asarray(model.predict(xte, num_iteration=_best_iteration(model)), dtype=float)
        name = f'event_ge{int(threshold)}_seed{seed}.txt'
        path = subdir / name
        tmp = path.with_suffix('.tmp')
        model.save_model(str(tmp))
        tmp.replace(path)
        val_probs.append(pv)
        test_probs.append(pt)
        best_iter = _best_iteration(model)
        best_auc = float(model.best_score.get('valid_0', {}).get('auc', float('nan')))
        models.append({'seed': int(seed), 'file': name, 'best_iteration': best_iter})
        histories.append({'seed': int(seed), 'best_iteration': best_iter,
                          'best_auc': best_auc,
                          'rows_positive_train': int(btr.sum()),
                          'rows_positive_val': int(bva.sum())})
        if progress:
            print(f'  event ge{int(threshold)} seed {seed}: iter={best_iter} val_auc={best_auc:.4f}',
                  flush=True)
    val_prob = np.mean(np.stack(val_probs, axis=0), axis=0)
    test_prob = np.mean(np.stack(test_probs, axis=0), axis=0)
    return {
        'threshold': float(threshold),
        'pos_weight': pos_weight,
        'models': models,
        'seeds': [int(s) for s in config.event_lgbm_seeds],
        'features': cols,
        'val_probability': val_prob,
        'test_probability': test_prob,
        'val_truth': yva_used,
        'test_truth': yte_used,
        'val_times': va_used_index.to_numpy(dtype='datetime64[ns]'),
        'test_times': te_used_index.to_numpy(dtype='datetime64[ns]'),
        'history': histories,
    }


def fit_tail_stack_and_reconstruct(base_val, base_test, event_val, event_test,
                                   times_val, truth_val, config: TieredConfig):
    """Fit validation-only tail stackers, reconstruct PMF and choose blend alpha."""
    base_val = normalize_mass(base_val)
    base_test = normalize_mass(base_test)
    y = np.asarray(truth_val, dtype=float)
    if len(y) != len(base_val):
        raise ValueError('Validation truth/PMF length mismatch')
    stack_models = {}
    q_val = np.zeros((len(base_val), len(EVENT_THRESHOLDS)), dtype=float)
    q_test = np.zeros((len(base_test), len(EVENT_THRESHOLDS)), dtype=float)
    for j, threshold in enumerate(EVENT_THRESHOLDS):
        bt_val = tail_probability_rows(base_val, threshold)
        bt_test = tail_probability_rows(base_test, threshold)
        if threshold in event_val:
            ev_val = np.asarray(event_val[threshold], dtype=float)
            ev_test = np.asarray(event_test[threshold], dtype=float)
            label = (y >= float(threshold)).astype(int)
            positives = int(label.sum())
            if positives >= 10 and (len(label) - positives) >= 10:
                x_val = np.column_stack([_logit_prob(bt_val), _logit_prob(ev_val)])
                x_test = np.column_stack([_logit_prob(bt_test), _logit_prob(ev_test)])
                lr = LogisticRegression(C=0.5, solver='lbfgs', max_iter=2000)
                lr.fit(x_val, label)
                q_val[:, j] = lr.predict_proba(x_val)[:, 1]
                q_test[:, j] = lr.predict_proba(x_test)[:, 1]
                stack_models[str(int(threshold))] = {
                    'kind': 'logit_stack',
                    'features': ['pmf_tail', 'event_lgbm'],
                    'coef': [float(v) for v in lr.coef_[0]],
                    'intercept': float(lr.intercept_[0]),
                    'val_positives_rows': positives,
                }
            else:
                q_val[:, j] = bt_val
                q_test[:, j] = bt_test
                stack_models[str(int(threshold))] = {
                    'kind': 'base_tail_fallback',
                    'val_positives_rows': positives,
                }
        else:
            q_val[:, j] = bt_val
            q_test[:, j] = bt_test
            stack_models[str(int(threshold))] = {
                'kind': 'base_tail_fallback',
                'val_positives_rows': int((y >= float(threshold)).sum()),
            }
    rec_val = reconstruct_pmf_from_tails(base_val, q_val)
    rec_test = reconstruct_pmf_from_tails(base_test, q_test)
    grid_rows = []
    best_crps = float('inf')
    for alpha in config.tail_blend_alphas:
        vp = normalize_mass((1.0 - alpha) * base_val + alpha * rec_val)
        crps = crps_rows(vp, y)
        best_crps = min(best_crps, crps)
        bins = target_bin_summary(times_val, y, tail_probability_rows(vp, 5.0))
        grid_rows.append({
            'alpha': float(alpha),
            'crps': float(crps),
            'nll': float(nll_rows(vp, y)),
            'tail5_ap': bins['ap'],
            'tail5_auc': bins['auc'],
        })
    feasible = [r for r in grid_rows
                if r['crps'] <= best_crps + float(config.tail_blend_crps_slack)]
    selected = max(
        feasible,
        key=lambda r: (r['tail5_ap'] if r['tail5_ap'] is not None else -1.0,
                       -r['crps'],
                       r['tail5_auc'] if r['tail5_auc'] is not None else -1.0))
    alpha = float(selected['alpha'])
    final_val = normalize_mass((1.0 - alpha) * base_val + alpha * rec_val)
    final_test = normalize_mass((1.0 - alpha) * base_test + alpha * rec_test)
    return {
        'stack_models': stack_models,
        'tail_blend_alpha': alpha,
        'tail_blend_grid': grid_rows,
        'validation_selection': selected,
        'val_reconstructed': rec_val,
        'test_reconstructed': rec_test,
        'val_probability': final_val,
        'test_probability': final_test,
    }


# ---------------------------------------------------------------------------
# Tiered transformer
# ---------------------------------------------------------------------------
class TieredTransformer(nn.Module):
    """Storm-aware causal transformer for the tiered 6-hour-horizon Kp task.

    A learnable forecast token is appended after the 72-hour causal context.
    It attends over the past window together with a learned attention-pooling
    head, the most recent encoded state and the window mean.  Three task heads
    share this representation: a 28-class Kp PMF, an explicit point forecast
    and auxiliary G1/G2/G3 peak-event logits.  The encoder only sees the
    past context; no future timestamps or targets enter the sequence.
    """

    def __init__(self, config: TieredConfig, n_features: int):
        super().__init__()
        self.config = config
        self.input_projection = nn.Linear(n_features, config.d_model)
        self.input_dropout = nn.Dropout(config.input_dropout)
        self.pos_encoding = PositionalEncoding(config.d_model, config.dropout,
                                               max_len=config.context_length + 1)
        self.forecast_token = nn.Parameter(torch.randn(1, 1, config.d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model, nhead=config.nhead,
            dim_feedforward=config.dim_feedforward, dropout=config.dropout,
            activation=config.activation, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, config.num_encoder_layers,
                                             enable_nested_tensor=False)
        self.layer_norm = nn.LayerNorm(config.d_model)
        self.attn_pool = nn.Linear(config.d_model, 1)
        self.shared = nn.Sequential(
            nn.Linear(config.d_model * 3, config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.kp_head = nn.Linear(config.d_model, 28)
        self.point_head = nn.Linear(config.d_model, 1)
        self.event_head = nn.Linear(config.d_model, 3)

    def forward(self, context):
        batch = context.shape[0]
        projected = self.input_projection(context)
        if self.training and self.config.input_noise > 0:
            projected = projected + torch.randn_like(projected) * self.config.input_noise
        projected = self.input_dropout(projected)
        token = self.forecast_token.expand(batch, 1, -1)
        hidden = self.layer_norm(self.encoder(self.pos_encoding(torch.cat([projected, token], dim=1))))
        state = hidden[:, :-1]
        forecast = hidden[:, -1]
        attn = torch.softmax(self.attn_pool(state).squeeze(-1), dim=-1)
        attended = (state * attn.unsqueeze(-1)).sum(dim=1)
        pooled = self.shared(torch.cat([forecast, state[:, -1], attended], dim=-1))
        return {
            'logits': self.kp_head(pooled),
            'point': 9.0 * torch.sigmoid(self.point_head(pooled).squeeze(-1)),
            'event_logits': self.event_head(pooled),
        }

    def compute_loss(self, output, batch):
        truth = batch['kp_targets'][:, 0].float()
        weight = torch.as_tensor(
            tier_sample_weights(truth.detach().cpu().numpy(), active=self.config.active_weight,
                                storm=self.config.storm_weight, severe=self.config.severe_weight),
            dtype=torch.float32, device=truth.device)
        tier = tier_loss_torch(output['logits'], truth, sample_weight=weight,
                               under_weight=self.config.under_weight, excess_weight=self.config.excess_weight)
        target_class = torch.round(truth * 3).long().clamp(0, 27)
        nll = F.cross_entropy(output['logits'].float(), target_class,
                              label_smoothing=self.config.label_smoothing)
        crps = crps_torch(output['logits'], truth)
        point_err = F.smooth_l1_loss(output['point'], truth, reduction='none', beta=0.5)
        under_penalty = torch.where((truth >= 5.0) & (output['point'] < truth),
                                    torch.tensor(self.config.under_weight, device=truth.device),
                                    torch.tensor(1.0, device=truth.device))
        tol = torch.where(truth < 4.0, torch.tensor(1.0, device=truth.device),
                          torch.where(truth < 6.0, torch.tensor(0.7, device=truth.device),
                                      torch.tensor(0.5, device=truth.device)))
        # Explicit mistake penalty: zero inside the tier tolerance, linear
        # outside it.  Storm under-predictions are already up-weighted.
        mistake = torch.clamp(torch.abs(output['point'] - truth) - tol, min=0.0)
        point_loss = (point_err * under_penalty * weight).mean()
        wrong_loss = (mistake * weight).mean()
        targets = torch.stack([(truth >= 5.0).float(), (truth >= 6.0).float(), (truth >= 7.0).float()], dim=-1)
        pos_weight = torch.tensor([1.5, 3.0, 5.0], device=truth.device)
        event_loss = F.binary_cross_entropy_with_logits(output['event_logits'], targets,
                                                        reduction='none', pos_weight=pos_weight)
        event_loss = (event_loss.mean(dim=-1) * weight).mean()
        total = (self.config.nll_weight * nll + self.config.tier_weight * tier +
                 self.config.crps_weight * crps +
                 self.config.point_weight * point_loss +
                 self.config.point_weight * self.config.wrong_weight * wrong_loss +
                 self.config.event_weight * event_loss)
        return {'total': total, 'nll': nll, 'tier': tier, 'crps': crps,
                'point': point_loss, 'wrong': wrong_loss, 'event': event_loss}


def _seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(name):
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if str(name).startswith('cuda') and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def _loader(dataset, batch_size, shuffle, seed, num_workers):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, generator=generator,
                      pin_memory=torch.cuda.is_available())


@torch.no_grad()
def _validate_transformer(model, loader, device, config):
    model.eval()
    probs, truths, total, count = [], [], 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        output = model(batch['context'])
        loss = model.compute_loss(output, batch)['total']
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite validation loss')
        n = len(batch['context'])
        total += float(loss) * n
        count += n
        probs.append(F.softmax(output['logits'].float(), dim=-1).cpu().numpy())
        truths.append(batch['kp_targets'][:, 0].cpu().numpy())
    p = np.concatenate(probs, axis=0)
    y = np.concatenate(truths, axis=0)
    point = tier_point(p)
    return {'loss': total / count, 'probability': p, 'truth': y,
            'tier_accuracy': float((np.abs(point - y) <= tier_tolerance(y) + TOL_EPS).mean()),
            'point': point}


def train_transformer_bag(config: TieredConfig, data, outdir=None, progress=True,
                          resume=False, only_seeds=None):
    outdir = Path(outdir or Path(config.output_dir) / 'transformer')
    outdir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(config.device)
    torch.set_num_threads(max(1, min(int(config.threads), os.cpu_count() or 1)))
    train_ds = data['datasets']['train']
    val_ds = data['datasets']['val']
    test_ds = data['datasets']['test']
    if config.smoke:
        train_ds.issue_positions = train_ds.issue_positions[:256]
        val_ds.issue_positions = val_ds.issue_positions[:128]
        test_ds.issue_positions = test_ds.issue_positions[:128]
    if progress:
        print(f'Transformer device={device}; features={train_ds.n_features}; rows={len(train_ds)}/{len(val_ds)}/{len(test_ds)}', flush=True)
    val_loader = _loader(val_ds, config.batch_size, False, config.seed, config.num_workers)
    test_loader = _loader(test_ds, config.batch_size, False, config.seed, config.num_workers)
    bag_val, bag_test, histories, checkpoints = [], [], [], []
    config_dict = asdict(config)
    only = set(int(x) for x in only_seeds) if only_seeds else None
    for seed in config.transformer_seeds:
        if only is not None and int(seed) not in only:
            continue
        path = outdir / f'transformer_seed{seed}.pt'
        resume_path = outdir / f'transformer_seed{seed}.resume.pt'
        if resume and path.exists():
            saved = torch.load(path, map_location='cpu', weights_only=False)
            compatible = (
                saved.get('schema') == SCHEMA and
                saved.get('config') == config_dict and
                saved.get('n_features') == train_ds.n_features and
                bool(saved.get('smoke')) == bool(config.smoke)
            )
            if compatible:
                model = TieredTransformer(config, train_ds.n_features).to(device)
                model.load_state_dict(saved['model_state'])
                val = _validate_transformer(model, val_loader, device, config)
                test = _validate_transformer(model, test_loader, device, config)
                bag_val.append(val['probability'])
                bag_test.append(test['probability'])
                checkpoints.append({'seed': int(seed), 'file': path.name,
                                    'best_epoch': saved['best_epoch'],
                                    'best_val_tier_accuracy': float(saved['best_val_tier_accuracy'])})
                histories.append({'seed': int(seed), 'history': saved['history']})
                resume_path.unlink(missing_ok=True)
                if progress:
                    print(f'  seed {seed}: reused saved checkpoint '
                          f'(best_epoch={saved["best_epoch"]})', flush=True)
                continue
            elif progress:
                print(f'  seed {seed}: ignoring incompatible saved checkpoint', flush=True)
        _seed_everything(seed)
        model = TieredTransformer(config, train_ds.n_features).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
        train_loader = _loader(train_ds, config.batch_size, True, seed, config.num_workers)
        best_score, best_loss, best_state, stale = -1.0, float('inf'), None, 0
        history = []
        epochs = 2 if config.smoke else config.epochs
        start_epoch = 1
        if resume and resume_path.exists():
            saved = torch.load(resume_path, map_location='cpu', weights_only=False)
            compatible = (
                saved.get('schema') == SCHEMA and
                saved.get('n_features') == train_ds.n_features and
                saved.get('config') == config_dict and
                int(saved.get('epoch', 0)) <= epochs
            )
            if compatible:
                model.load_state_dict(saved['model_state'])
                optimizer.load_state_dict(saved['optimizer_state'])
                scheduler.load_state_dict(saved['scheduler_state'])
                best_score = float(saved['best_score'])
                best_loss = float(saved['best_loss'])
                best_state = saved['best_state']
                stale = int(saved['stale'])
                history = list(saved['history'])
                start_epoch = int(saved['epoch']) + 1
                if stale >= config.patience:
                    start_epoch = epochs + 1
                generator = getattr(train_loader, 'generator', None)
                if generator is not None and saved.get('loader_generator_state') is not None:
                    generator.set_state(saved['loader_generator_state'])
                if saved.get('torch_rng_state') is not None:
                    torch.set_rng_state(saved['torch_rng_state'])
                if saved.get('cuda_rng_state') is not None and torch.cuda.is_available():
                    torch.cuda.set_rng_state_all(saved['cuda_rng_state'])
                if progress:
                    print(f'  seed {seed}: resumed from epoch {start_epoch - 1}/{epochs} '
                          f'(best val tier={best_score:.4f})', flush=True)
            elif progress:
                print(f'  seed {seed}: ignoring incompatible resume state', flush=True)
        for epoch in range(start_epoch, epochs + 1):
            model.train()
            total, count = 0.0, 0
            for batch in train_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                loss = model.compute_loss(model(batch['context']), batch)['total']
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite training loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm, error_if_nonfinite=True)
                optimizer.step()
                n = len(batch['context'])
                total += float(loss.detach()) * n
                count += n
            scheduler.step()
            val = _validate_transformer(model, val_loader, device, config)
            entry = {'epoch': epoch, 'train_loss': total / count, 'val_loss': val['loss'],
                     'val_tier_accuracy': val['tier_accuracy']}
            history.append(entry)
            if progress:
                print(f'  seed {seed} epoch {epoch}/{epochs}: train={entry["train_loss"]:.4f} '
                      f'val={entry["val_loss"]:.4f} tier={entry["val_tier_accuracy"]:.4f}', flush=True)
            score = (val['tier_accuracy'], -val['loss'])
            if score > (best_score, -best_loss):
                best_score, best_loss = val['tier_accuracy'], val['loss']
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if resume:
                state = {
                    'schema': SCHEMA,
                    'config': config_dict,
                    'n_features': train_ds.n_features,
                    'epoch': epoch,
                    'model_state': model.state_dict(),
                    'optimizer_state': optimizer.state_dict(),
                    'scheduler_state': scheduler.state_dict(),
                    'best_score': float(best_score),
                    'best_loss': float(best_loss),
                    'best_state': best_state,
                    'stale': int(stale),
                    'history': history,
                    'torch_rng_state': torch.get_rng_state(),
                    'cuda_rng_state': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    'loader_generator_state': (train_loader.generator.get_state()
                                               if getattr(train_loader, 'generator', None) is not None else None),
                }
                tmp_state = resume_path.with_suffix('.tmp')
                torch.save(state, tmp_state)
                tmp_state.replace(resume_path)
            if stale >= config.patience:
                break
        if best_state is None:
            raise RuntimeError('Transformer training produced no checkpoint')
        model.load_state_dict(best_state)
        val = _validate_transformer(model, val_loader, device, config)
        test = _validate_transformer(model, test_loader, device, config)
        bag_val.append(val['probability'])
        bag_test.append(test['probability'])
        payload = {
            'schema': SCHEMA,
            'config': config_dict,
            'n_features': train_ds.n_features,
            'scaler': train_ds.scaler.state_dict(),
            'feature_columns': list(train_ds.feature_columns),
            'model_state': best_state,
            'history': history,
            'best_epoch': max(history, key=lambda x: (x['val_tier_accuracy'], -x['val_loss']))['epoch'],
            'best_val_tier_accuracy': float(best_score),
            'archive_revision_aware': False,
            'smoke': bool(config.smoke),
        }
        tmp = path.with_suffix('.tmp')
        torch.save(payload, tmp)
        tmp.replace(path)
        resume_path.unlink(missing_ok=True)
        checkpoints.append({'seed': int(seed), 'file': path.name, 'best_epoch': payload['best_epoch'],
                            'best_val_tier_accuracy': float(best_score)})
        histories.append({'seed': int(seed), 'history': history})
    val_prob = normalize_mass(np.mean(np.stack(bag_val, axis=0), axis=0))
    test_prob = normalize_mass(np.mean(np.stack(bag_test, axis=0), axis=0))
    result = {
        'models': checkpoints,
        'seeds': [int(s) for s in config.transformer_seeds],
        'val_probability': val_prob,
        'test_probability': test_prob,
        'val_truth': val['truth'],
        'test_truth': test['truth'],
        'val_times': np.asarray([data['raw'].index[p] for p in val_ds.issue_positions], dtype='datetime64[ns]'),
        'test_times': np.asarray([data['raw'].index[p] for p in test_ds.issue_positions], dtype='datetime64[ns]'),
        'history': histories,
    }
    return result


# ---------------------------------------------------------------------------
# Ensemble, artifact I/O and evaluation
# ---------------------------------------------------------------------------
def _atomic_json(path, payload):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def align_components(bundles):
    """Join any number of named component bundles by exact UTC issue time.

    Every component must cover unique issue times.  Only the intersection is
    retained, and truths must agree on that intersection; misalignment fails
    closed instead of silently reordering rows.
    """
    if len(bundles) < 2:
        raise ValueError('At least two components are required for alignment')
    names = list(bundles)
    out = {}
    for split in ('val', 'test'):
        times_key, truth_key, prob_key = f'{split}_times', f'{split}_truth', f'{split}_probability'
        times = {}
        for name in names:
            t = np.asarray(bundles[name][times_key], dtype='datetime64[ns]')
            y = np.asarray(bundles[name][truth_key], dtype=float)
            p = np.asarray(bundles[name][prob_key], dtype=float)
            if t.ndim != 1 or len(t) != len(y) or p.shape != (len(t), 28):
                raise ValueError(f'Invalid {split} arrays for component {name}')
            if len(np.unique(t)) != len(t):
                raise ValueError(f'Duplicate {split} issue times for component {name}')
            times[name] = t
        common = times[names[0]]
        for name in names[1:]:
            common = np.intersect1d(common, times[name], assume_unique=True)
        if len(common) == 0:
            raise ValueError(f'No aligned rows for {split}')
        aligned = {'times': common}
        truth_ref = None
        for name in names:
            matched, i_common, i_comp = np.intersect1d(
                common, times[name], assume_unique=True, return_indices=True)
            if not np.array_equal(matched, common) or not np.array_equal(i_common, np.arange(len(common))):
                raise RuntimeError(f'Alignment index inconsistency for {name} {split}')
            truth = np.asarray(bundles[name][truth_key], dtype=float)[i_comp]
            if truth_ref is None:
                truth_ref = truth
                aligned['truth'] = truth
            elif not np.allclose(truth, truth_ref, rtol=0.0, atol=1e-6):
                raise ValueError(f'{split.capitalize()} truth mismatch between components')
            aligned[name] = np.asarray(bundles[name][prob_key], dtype=float)[i_comp]
        out[split] = aligned
    return out


def align_component(lgbm, transformer):
    """Join LGBM and transformer predictions by exact UTC issue time."""
    return align_components({'lgbm': lgbm, 'transformer': transformer})


def fit_tier_temperature(mass, truth):
    """Validation-only temperature that maximises tier accuracy.

    NLL calibration can over-sharpen probabilities and hurt the asymmetric
    tier rule, so the grid includes T=1 and is scored on the primary metric
    first, then weighted MAE and closeness to T=1 (deterministic tie-break).
    """
    p = normalize_mass(mass)
    y = np.asarray(truth, dtype=float)
    grid = np.unique(np.r_[1.0, np.geomspace(0.5, 4.0, 49)])
    best = None
    for temperature in grid:
        z = apply_temperature(p, float(temperature))
        m = tier_metrics(tier_point(z), y)
        score = (m['tier_accuracy'], -m['tier_weighted_mae'],
                 -abs(math.log(float(temperature))))
        if best is None or score > best[0]:
            best = (score, float(temperature))
    return best[1]


def _simplex_grid(k, steps=20):
    """Deterministic weight grid on the probability simplex, step=1/steps."""
    if k < 1:
        raise ValueError('k must be positive')

    def recurse(prefix, remaining, slots):
        if slots == 1:
            yield tuple(prefix + [remaining])
            return
        for units in range(remaining + 1):
            yield from recurse(prefix + [units], remaining - units, slots - 1)

    for units in recurse([], int(steps), int(k)):
        yield tuple(x / float(steps) for x in units)


def fit_ensemble(components, config: TieredConfig):
    """Fit tier-aware temperatures and blend weights on validation only.

    Each LGBM objective candidate and the transformer get their own
    validation-optimal temperature.  All calibrated components are then mixed
    with a deterministic simplex-grid search maximizing validation tier
    accuracy, then minimizing tier-weighted MAE.  Ties prefer fewer active
    components and more concentrated weights.  Test arrays are only used to
    apply the already-fitted temperatures and weights, never for selection.
    """
    val, test = components['val'], components['test']
    y = val['truth']
    names = [name for name in val if name not in ('times', 'truth')]
    lgbm_names = [name for name in names if name.startswith('lgbm_')]
    if 'transformer' not in names or not lgbm_names or set(names) != set(lgbm_names) | {'transformer'}:
        raise ValueError('Ensemble components must be lgbm_* candidates plus transformer')
    for name in names:
        if len(test[name]) != len(test['truth']):
            raise ValueError(f'Test row mismatch for component {name}')
    out = {'schema': SCHEMA, 'horizon': HORIZON, 'tolerance': TIER_TOLS, 'components': {}}
    calibrated = {'val': {}, 'test': {}}
    for name in names:
        temp = fit_tier_temperature(val[name], y)
        calibrated['val'][name] = apply_temperature(val[name], temp)
        calibrated['test'][name] = apply_temperature(test[name], temp)
        out['components'][name] = {'temperature': float(temp)}

    best = None
    for weights in _simplex_grid(len(names)):
        vp = normalize_mass(sum(w * calibrated['val'][name]
                                for w, name in zip(weights, names)))
        metrics = tier_metrics(tier_point(vp), y)
        active = sum(1 for w in weights if w > 0.0)
        score = (metrics['tier_accuracy'], -metrics['tier_weighted_mae'],
                 -active, sum(w * w for w in weights))
        if best is None or score > best[0]:
            best = (score, weights, metrics)
    chosen = {name: float(w) for name, w in zip(names, best[1])}
    weight_lgbm = float(sum(chosen[name] for name in lgbm_names))
    if weight_lgbm > 0.0:
        lgbm_obj_weights = {name: chosen[name] / weight_lgbm for name in lgbm_names}
    else:
        # The saved LGBM reference bag is not used by the blend in this case,
        # but must still be a valid normalized PMF.  Pick the best single LGBM
        # objective by validation tier accuracy and weighted MAE.
        best_lgbm = max(
            lgbm_names,
            key=lambda name: (
                tier_metrics(tier_point(calibrated['val'][name]), y)['tier_accuracy'],
                -tier_metrics(tier_point(calibrated['val'][name]), y)['tier_weighted_mae'],
            ),
        )
        lgbm_obj_weights = {name: float(name == best_lgbm) for name in lgbm_names}

    lgbm_bag = {}
    for split in ('val', 'test'):
        lgbm_bag[split] = normalize_mass(sum(
            lgbm_obj_weights[name] * calibrated[split][name] for name in lgbm_names))
    val_prob = normalize_mass(sum(chosen[name] * calibrated['val'][name] for name in names))
    test_prob = normalize_mass(sum(chosen[name] * calibrated['test'][name] for name in names))
    out.update({
        'component_names': names,
        'blend_weights': chosen,
        'lgbm_objective_weights': {name: float(w) for name, w in lgbm_obj_weights.items()},
        'weight_lgbm': weight_lgbm,
        'weight_transformer': float(chosen['transformer']),
        'validation_selection': {'tier_accuracy': best[2]['tier_accuracy'],
                                 'tier_weighted_mae': best[2]['tier_weighted_mae']},
        'val_lgbm': lgbm_bag['val'],
        'test_lgbm': lgbm_bag['test'],
        'val_transformer': calibrated['val']['transformer'],
        'test_transformer': calibrated['test']['transformer'],
        'val_probability': val_prob,
        'test_probability': test_prob,
        'val_truth': y,
        'test_truth': test['truth'],
        'val_times': val['times'],
        'test_times': test['times'],
    })
    return out


def _load_artifact_bundle(path):
    with np.load(path, allow_pickle=False) as z:
        if 'schema' not in z.files or str(z['schema'].item()) != SCHEMA:
            raise ValueError(f'Unsupported artifact schema: {path}')
        if 'horizon' not in z.files or int(z['horizon'].item()) != HORIZON:
            raise ValueError(f'Unsupported artifact horizon: {path}')
        out = {}
        for split in ('val', 'test'):
            times = z[f'{split}_issue_time'].astype('datetime64[ns]')
            truth = z[f'{split}_truth'].astype(float)
            prob = normalize_mass(z[f'{split}_probability'].astype(float))
            if (times.ndim != 1 or truth.ndim != 1 or len(times) != len(truth) or
                    prob.shape != (len(truth), 28) or not np.isfinite(truth).all()):
                raise ValueError(f'Invalid bundle arrays for {split} in {path}')
            out[split] = {'times': times, 'truth': truth, 'probability': prob}
        return out


def evaluate_artifact(artifact_dir='models/tiered_6h_v1', *, save=True):
    artifact_dir = Path(artifact_dir)
    TieredConfig(**json.loads((artifact_dir / 'config.json').read_text(encoding='utf-8')))
    bundles = {
        'lgbm_bag': _load_artifact_bundle(artifact_dir / 'lgbm_predictions.npz'),
        'transformer_bag': _load_artifact_bundle(artifact_dir / 'transformer_predictions.npz'),
        'tiered_ensemble': _load_artifact_bundle(artifact_dir / 'ensemble_predictions.npz'),
    }
    result = {'schema': SCHEMA, 'horizon': HORIZON, 'tolerance': TIER_TOLS, 'splits': {}}
    for split in ('val', 'test'):
        base = bundles['tiered_ensemble'][split]
        truth = base['truth']
        for name, bundle in bundles.items():
            part = bundle[split]
            if not np.array_equal(part['times'], base['times']):
                raise ValueError(f'Time mismatch for {name} {split}')
            if not np.allclose(part['truth'], truth, rtol=0.0, atol=TOL_EPS):
                raise ValueError(f'Truth mismatch for {name} {split}')
        split_out = {'samples': int(len(truth)), 'models': {}}
        for name, bundle in bundles.items():
            p = bundle[split]['probability']
            entry = {'point_rules': {}}
            for rule in ('tier', 'standard', 'mean'):
                point = point_from_distribution(p, rule)
                entry['point_rules'][rule] = tier_metrics(point, truth)
            point = point_from_distribution(p, 'tier')
            entry.update(tier_metrics(point, truth))
            entry['crps'] = float(np.sum((np.cumsum(p, axis=-1)[:, :-1] -
                                          (np.rint(truth * 3).astype(int)[:, None] <= np.arange(27)[None, :])) ** 2,
                                         axis=-1).mean() / 3.0)
            split_out['models'][name] = entry
        result['splits'][split] = split_out
    if save:
        _atomic_json(artifact_dir / 'metrics.json', result)
    return result


def save_predictions(path, *, split, times, truth, probability):
    np.savez_compressed(path,
                        issue_time=np.asarray(times, dtype='datetime64[ns]'),
                        truth=np.asarray(truth, dtype=np.float32),
                        probability=np.asarray(probability, dtype=np.float32),
                        schema=np.asarray(SCHEMA))


def load_predictions(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
