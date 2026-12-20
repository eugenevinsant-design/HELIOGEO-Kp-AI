"""Per-horizon causal Kp model selection and operational routing.

Each horizon h in (1, 3, 6, 10, 24) has its own frozen choice of model.
Candidate predictions are compared on the same UTC issue times and targets
Kp(issue_time + h). Weights/temperatures/thresholds are fitted on validation
2023 only; the 2024-2025 period is a retrospective test that was already used
elsewhere in the project and is never used for selection.

Availability contract (archive proxy, not a reconstruction of real vintages):
  * hourly solar-wind observations use observation_lag_hours=1;
  * Kp features use the last completed 3-hour bin with a 1-hour publication
    delay proxy (`completed_kp_proxy`);
  * target is the Kp value of the 3-hour bin containing issue_time + h.
At inference the raw archive is truncated at issue_time before any features
or targets are computed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import completed_kp_proxy, hourly_grid, load_hourly_frame
from .forecast_kp import MODEL as CHRONOS_MODEL, CONTEXT as CHRONOS_CONTEXT
from .probability import (
    apply_temperature,
    decision_thresholds,
    distribution_metrics,
    fit_temperature,
    normalize_mass,
    summarize_mass,
)
from .stacked_ensemble import chronos_many, sha256_file, transformer_many, utc_naive

SCHEMA = 'horizon_best_v1'
HORIZONS = (1, 3, 6, 10, 24)
MODELS = ('lgbm', 'physics', 'transition', 'transformer', 'chronos')
LGBM_MODELS = ('lgbm', 'physics', 'transition')
NEURAL_MODELS = ('transformer', 'chronos')
# Simplicity order used only as the final deterministic tie-break.
SIMPLICITY = {'transition': 0, 'physics': 1, 'lgbm': 2, 'transformer': 3, 'chronos': 4}
OBSERVATION_LAG_HOURS = 1
KP_PUBLICATION_DELAY_HOURS = 1


def _atomic_json(path, payload):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def target_bin(issue_time, h):
    """Return target_time and the 3-hour Kp bin boundaries containing it."""
    issue = pd.Timestamp(issue_time)
    target = issue + pd.Timedelta(hours=int(h))
    start = target.floor('3h')
    return target, start, start + pd.Timedelta(hours=3)


def load_cache_any(path):
    """Load a timestamp-keyed cache with arbitrary horizon/model axes."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        times = data['issue_time'].astype('datetime64[ns]')
        horizons = tuple(int(x) for x in data['horizons'])
        names = tuple(str(x) for x in data['models'])
        truth = data['truth'].astype(float)
        probability = data['probability'].astype(float)
        metadata = json.loads(str(data['metadata'].item())) if 'metadata' in data.files else None
    if times.ndim != 1 or not len(times) or np.isnat(times).any() or len(np.unique(times)) != len(times) or not np.all(times[1:] > times[:-1]):
        raise ValueError(f'Cache has invalid/unsorted/duplicate issue_time: {path}')
    if len(set(horizons)) != len(horizons) or len(set(names)) != len(names):
        raise ValueError(f'Cache has duplicate horizons or model names: {path}')
    if truth.shape != (len(times), len(horizons)) or probability.shape != (len(times), len(horizons), len(names), 28):
        raise ValueError(f'Cache shape mismatch: {path}')
    if not np.isfinite(truth).all() or (truth < 0).any() or (truth > 9).any():
        raise ValueError(f'Cache has invalid truth: {path}')
    if np.isinf(probability).any() or (probability < -1e-8).any():
        raise ValueError(f'Cache has invalid probability mass: {path}')
    return {
        'times': times,
        'horizons': horizons,
        'names': names,
        'truth': truth,
        'probability': probability,
        'metadata': metadata,
        'path': str(path),
    }


def _intersect(left, right):
    return np.intersect1d(left, right, assume_unique=True, return_indices=True)


def _take_models(cache, rows, h):
    hi = cache['horizons'].index(h)
    return {name: cache['probability'][rows, hi, j] for j, name in enumerate(cache['names'])}


def load_split_data(lgbm_dir, neural_dir, h1_dir, split):
    """Join all candidates by exact UTC timestamps for one split.

    Returns a dict keyed by integer horizon. Each entry has times, truth,
    candidates (five PMFs on the common matched rows), matched count and
    valid count. A row is valid only if truth and all five candidate PMFs are
    finite. The 1h candidates use the separate 1h LightGBM/physics/transition
    checkpoint trained on Kp(t+1).
    """
    l2 = load_cache_any(Path(lgbm_dir) / f'{split}_predictions.npz')
    nn = load_cache_any(Path(neural_dir) / f'{split}_neural.npz')
    h1 = load_cache_any(Path(h1_dir) / f'{split}_predictions.npz')
    if set(l2['names']) != set(LGBM_MODELS) or set(l2['horizons']) != {3, 6, 10, 24}:
        raise ValueError('Unexpected LightGBM v2 cache schema')
    if set(h1['names']) != set(LGBM_MODELS) or tuple(h1['horizons']) != (1,):
        raise ValueError('Unexpected 1h LightGBM cache schema')
    if tuple(nn['names']) != NEURAL_MODELS or set(nn['horizons']) != set(HORIZONS):
        raise ValueError('Unexpected neural cache schema')
    meta = nn.get('metadata') or {}
    if meta.get('schema') != SCHEMA or meta.get('smoke') is not False:
        raise ValueError('Unverified neural cache')
    if meta.get('horizons') not in (None, list(HORIZONS)):
        raise ValueError('Neural cache horizons do not match the router schema')
    common, i2, ineu = _intersect(l2['times'], nn['times'])
    if not len(common):
        raise ValueError('No common UTC issue times between LightGBM and neural caches')
    for h in (3, 6, 10, 24):
        a = l2['truth'][i2, l2['horizons'].index(h)]
        b = nn['truth'][ineu, nn['horizons'].index(h)]
        if not np.allclose(a, b, rtol=0, atol=1e-6):
            raise ValueError(f'Truth mismatch between caches for {h}h')
    result = {}
    # 3/6/10/24h: intersection of the regular LightGBM and neural caches.
    for h in (3, 6, 10, 24):
        hi = nn['horizons'].index(h)
        truth = l2['truth'][i2, l2['horizons'].index(h)]
        cands = _take_models(l2, i2, h)
        cands.update(_take_models(nn, ineu, h))
        if set(cands) != set(MODELS):
            raise ValueError(f'Incomplete candidate set for {h}h')
        good = np.isfinite(truth) & (truth >= 0) & (truth <= 9)
        for arr in cands.values():
            good &= np.isfinite(arr).all(axis=1)
        tempos = common
        result[h] = {
            'times': tempos[good],
            'truth': truth[good],
            'candidates': {m: normalize_mass(p[good]) for m, p in cands.items()},
            'matched': int(len(common)),
            'valid': int(good.sum()),
        }
    # 1h: LGBM/physics/transition come from the dedicated 1h checkpoint.
    common1, ic, ih1 = _intersect(common, h1['times'])
    if not len(common1):
        raise ValueError('No common UTC issue times for the 1h checkpoint')
    if not np.allclose(h1['truth'][ih1, 0], nn['truth'][ineu[ic], nn['horizons'].index(1)], rtol=0, atol=1e-6):
        raise ValueError('Truth mismatch between caches for 1h')
    truth = h1['truth'][ih1, 0]
    cands = _take_models(h1, ih1, 1)
    cands.update(_take_models(nn, ineu[ic], 1))
    if set(cands) != set(MODELS):
        raise ValueError('Incomplete candidate set for 1h')
    good = np.isfinite(truth) & (truth >= 0) & (truth <= 9)
    for arr in cands.values():
        good &= np.isfinite(arr).all(axis=1)
    result[1] = {
        'times': common1[good],
        'truth': truth[good],
        'candidates': {m: normalize_mass(p[good]) for m, p in cands.items()},
        'matched': int(len(common1)),
        'valid': int(good.sum()),
    }
    return result


def check_split_times(times, h, start, end):
    index = pd.DatetimeIndex(times)
    close = (index + pd.Timedelta(hours=int(h))).floor('3h') + pd.Timedelta(hours=3)
    ok = (index >= pd.Timestamp(start)) & (index < pd.Timestamp(end)) & (close <= pd.Timestamp(end))
    if not ok.all():
        raise ValueError(f'Horizon {h}h cache contains rows outside its purged evaluation split')


def select_best_model(validation_metrics, models=MODELS):
    """Deterministic validation-only selection.

    Primary: highest +/-0.5 accuracy. Tie: lower MAE. Final tie: simpler model
    in SIMPLICITY order. Test metrics are never an argument to this function.
    """
    if not models:
        raise ValueError('No candidate models')
    for m in models:
        if m not in validation_metrics:
            raise ValueError(f'Missing validation metrics for {m}')
    return max(
        models,
        key=lambda m: (
            float(validation_metrics[m]['kp_accuracy_0_5']),
            -float(validation_metrics[m]['kp_mae']),
            -SIMPLICITY[m],
        ),
    )


def _persistence(raw, times, h):
    """Last completed Kp bin (with proxy delay) as a point mass baseline."""
    if not len(times):
        return np.zeros((0, 28)), np.zeros(0, dtype=float), np.zeros(0, dtype=bool)
    index = pd.DatetimeIndex(times)
    available = completed_kp_proxy(raw).reindex(index).to_numpy(dtype=float)
    truth = raw['kp'].shift(-int(h)).reindex(index).to_numpy(dtype=float)
    valid = np.isfinite(available) & (available >= 0) & (available <= 9) & np.isfinite(truth) & (truth >= 0) & (truth <= 9)
    mass = np.zeros((len(index), 28), dtype=float)
    idx = np.rint(np.clip(available[valid], 0, 9) * 3).astype(int)
    mass[np.flatnonzero(valid), idx] = 1.0
    return mass, truth, valid


def fit_policy(
    *,
    lgbm_dir='models/lgbm_v2',
    neural_dir='models/horizon_best_v1',
    h1_dir=None,
    transformer_path='models/transformer_v2/best_model.pt',
    data_dir='data',
    raw=None,
):
    """Fit per-horizon model choices on 2023 validation and report 2024-25 test."""
    lgbm_dir = Path(lgbm_dir)
    neural_dir = Path(neural_dir)
    h1_dir = Path(h1_dir) if h1_dir is not None else neural_dir / 'lgbm_h1'
    lmeta = json.loads((lgbm_dir / 'meta.json').read_text(encoding='utf-8'))
    h1meta = json.loads((h1_dir / 'meta.json').read_text(encoding='utf-8'))
    if lmeta.get('smoke') or h1meta.get('smoke'):
        raise ValueError('Smoke caches cannot train the final horizon router')
    if tuple(h1meta.get('config', {}).get('prediction_horizons', ())) != (1,):
        raise ValueError('1h checkpoint was not trained for horizon 1 only')
    val = load_split_data(lgbm_dir, neural_dir, h1_dir, 'val')
    test = load_split_data(lgbm_dir, neural_dir, h1_dir, 'test')
    for h in HORIZONS:
        check_split_times(val[h]['times'], h, '2023-01-01', '2024-01-01')
        check_split_times(test[h]['times'], h, '2024-01-01', '2026-01-01')
    transformer_sha = sha256_file(transformer_path)
    nnmeta = load_cache_any(neural_dir / 'val_neural.npz')['metadata'] or {}
    if nnmeta.get('transformer_sha256') != transformer_sha or nnmeta.get('chronos_model') != CHRONOS_MODEL:
        raise ValueError('Neural cache does not match the transformer checkpoint or Chronos model')
    if nnmeta.get('stride_hours') != 1:
        raise ValueError('Horizon router requires full hourly issue grid (stride_hours=1)')
    if raw is None:
        raw = load_hourly_frame(list(range(2014, 2026)), data_dir=data_dir, strict=True)
    raw = hourly_grid(raw)

    policy = {
        'schema': SCHEMA,
        'version': '1.0',
        'horizons': {},
        'candidate_models': list(MODELS),
        'selection_protocol': 'validation 2023: max kp_accuracy_0_5; tie-break lower kp_mae, then SIMPLICITY order; test never used for selection',
        'lag_contract': {
            'target': 'Kp of the 3-hour bin containing issue_time + h',
            'target_lag_hours': 'h (per horizon, stored below)',
            'hourly_observation_lag_hours': OBSERVATION_LAG_HOURS,
            'kp_publication_delay_hours': KP_PUBLICATION_DELAY_HOURS,
            'archive_proxy': True,
            'note': 'Inputs use only data available at issue_time: hourly fields are lagged by 1h; Kp uses the last completed 3h bin with a 1h proxy delay. No revision-aware vintage archive is available.',
        },
        'model_artifacts': {
            'transformer_sha256': transformer_sha,
            'chronos_model': CHRONOS_MODEL,
            'chronos_context_hours': CHRONOS_CONTEXT,
            'lgbm_v2_meta_sha256': sha256_file(lgbm_dir / 'meta.json'),
            'lgbm_h1_meta_sha256': sha256_file(h1_dir / 'meta.json'),
        },
        'archive_revision_aware': False,
        'foundation_pretraining_cutoff_known': False,
        'retro_test_previously_used': True,
        'operational_status': 'validation_fitted_archive_research',
    }
    report = {
        'schema': SCHEMA,
        'archive_revision_aware': False,
        'historical_test_previously_used': True,
        'selection_protocol': policy['selection_protocol'],
        'coverage': {'val': {}, 'test': {}},
        'horizons': {},
    }
    for h in HORIZONS:
        v, t = val[h], test[h]
        if not len(v['times']) or not len(t['times']):
            raise ValueError(f'No validation/test rows for {h}h')
        yv, yt = v['truth'], t['truth']
        vc = {m: v['candidates'][m].copy() for m in MODELS}
        tc = {m: t['candidates'][m].copy() for m in MODELS}
        # Chronos is the only candidate whose raw PMF still needs temperature scaling.
        chronos_t = fit_temperature(vc['chronos'], yv)
        vc['chronos'] = apply_temperature(vc['chronos'], chronos_t)
        tc['chronos'] = apply_temperature(tc['chronos'], chronos_t)
        candidate_metrics = {}
        thresholds = {}
        for m in MODELS:
            th = decision_thresholds(vc[m], yv)
            thresholds[m] = th
            candidate_metrics[m] = {
                'validation': distribution_metrics(vc[m], yv, th),
                'test': distribution_metrics(tc[m], yt, th),
                'thresholds': th,
            }
        best = select_best_model({m: candidate_metrics[m]['validation'] for m in MODELS})
        # Persistence baseline (not a selectable model).
        pv_mass, pv_truth, pv_valid = _persistence(raw, v['times'], h)
        pt_mass, pt_truth, pt_valid = _persistence(raw, t['times'], h)
        persistence = {'validation': None, 'test': None}
        if pv_valid.any() and pt_valid.any():
            pv_p = pv_mass[pv_valid]
            pt_p = pt_mass[pt_valid]
            pth = decision_thresholds(pv_p, pv_truth[pv_valid])
            persistence = {
                'validation': distribution_metrics(pv_p, pv_truth[pv_valid], pth),
                'test': distribution_metrics(pt_p, pt_truth[pt_valid], pth),
                'validation_rows': int(pv_valid.sum()),
                'test_rows': int(pt_valid.sum()),
            }
        ranking = sorted(
            MODELS,
            key=lambda m: (
                -float(candidate_metrics[m]['validation']['kp_accuracy_0_5']),
                float(candidate_metrics[m]['validation']['kp_mae']),
                SIMPLICITY[m],
            ),
        )
        policy['horizons'][str(h)] = {
            'model': best,
            'target_lag_hours': int(h),
            'target_bin_hours': 3,
            'hourly_observation_lag_hours': OBSERVATION_LAG_HOURS,
            'kp_publication_delay_hours': KP_PUBLICATION_DELAY_HOURS,
            'chronos_temperature': float(chronos_t),
            'thresholds': thresholds[best],
        }
        report['coverage']['val'][str(h)] = {
            'valid': int(len(v['times'])),
            'matched': v['matched'],
        }
        report['coverage']['test'][str(h)] = {
            'valid': int(len(t['times'])),
            'matched': t['matched'],
        }
        report['horizons'][str(h)] = {
            'selected_model': best,
            'validation_ranking': ranking,
            'chronos_temperature': float(chronos_t),
            'thresholds': thresholds,
            'validation': {m: candidate_metrics[m]['validation'] for m in MODELS},
            'test': {m: candidate_metrics[m]['test'] for m in MODELS},
            'baseline_persistence': persistence,
            'selected': {
                'model': best,
                'validation': candidate_metrics[best]['validation'],
                'test': candidate_metrics[best]['test'],
                'thresholds': thresholds[best],
            },
        }
        sel = candidate_metrics[best]
        print(
            f'{h}h selected={best} val +/-0.5={sel["validation"]["kp_accuracy_0_5"]:.4f} '
            f'MAE={sel["validation"]["kp_mae"]:.4f} | retro-test +/-0.5={sel["test"]["kp_accuracy_0_5"]:.4f} '
            f'MAE={sel["test"]["kp_mae"]:.4f} | val ranking={ranking}',
            flush=True,
        )
    _atomic_json(neural_dir / 'policy.json', policy)
    _atomic_json(neural_dir / 'metrics.json', report)
    print(f'Saved {neural_dir / "policy.json"} and metrics.json', flush=True)
    return policy, report


class HorizonBestForecaster:
    """Operationally route each horizon to its validation-selected model."""

    def __init__(
        self,
        model_dir='models/horizon_best_v1',
        *,
        lgbm_dir='models/lgbm_v2',
        h1_dir=None,
        transformer_path='models/transformer_v2/best_model.pt',
        device='auto',
        policy=None,
    ):
        self.model_dir = Path(model_dir)
        self.lgbm_dir = Path(lgbm_dir)
        self.h1_dir = Path(h1_dir) if h1_dir is not None else self.model_dir / 'lgbm_h1'
        self.transformer_path = str(transformer_path)
        self.device = device
        if policy is None:
            policy = json.loads((self.model_dir / 'policy.json').read_text(encoding='utf-8'))
        self.policy = policy
        if policy.get('schema') != SCHEMA or tuple(policy.get('candidate_models', ())) != MODELS:
            raise ValueError('Incompatible horizon-router policy')
        hz = policy.get('horizons', {})
        if set(hz) != {str(h) for h in HORIZONS}:
            raise ValueError('Policy does not define every required horizon')
        for h in HORIZONS:
            if hz[str(h)].get('model') not in MODELS or int(hz[str(h)].get('target_lag_hours', -1)) != h:
                raise ValueError(f'Invalid policy entry for {h}h')
        art = policy.get('model_artifacts', {})
        if art.get('transformer_sha256') != sha256_file(self.transformer_path):
            raise ValueError('Transformer checkpoint changed; horizon policy must be refitted')
        if art.get('lgbm_v2_meta_sha256') != sha256_file(self.lgbm_dir / 'meta.json'):
            raise ValueError('LightGBM v2 artifact changed; horizon policy must be refitted')
        if art.get('lgbm_h1_meta_sha256') != sha256_file(self.h1_dir / 'meta.json'):
            raise ValueError('LightGBM 1h artifact changed; horizon policy must be refitted')
        self._lgbm_v2 = None
        self._lgbm_h1 = None
        self._transformer = None

    def _get_lgbm_v2(self):
        if self._lgbm_v2 is None:
            from .distributional_lgbm import LGBMForecaster
            self._lgbm_v2 = LGBMForecaster(self.lgbm_dir)
        return self._lgbm_v2

    def _get_lgbm_h1(self):
        if self._lgbm_h1 is None:
            from .distributional_lgbm import LGBMForecaster
            self._lgbm_h1 = LGBMForecaster(self.h1_dir)
        return self._lgbm_h1

    def _get_transformer(self):
        if self._transformer is None:
            from swx_transformer.config import Config
            from swx_transformer.predict import StormPredictor
            self._transformer = StormPredictor(Config(device=self.device), self.transformer_path)
        return self._transformer

    def predict(self, timestamp, df):
        """Strict causal forecast for every horizon using only the routed model."""
        ts = utc_naive(timestamp)
        raw = hourly_grid(df)
        if ts not in raw.index:
            raise ValueError('Issue outside archive frame')
        raw = raw.loc[:ts]
        routes = {h: self.policy['horizons'][str(h)]['model'] for h in HORIZONS}
        predictions = {}

        # LightGBM group is only evaluated when at least one horizon routes to it.
        lgb_cache = {}
        for h in HORIZONS:
            m = routes[h]
            if m in LGBM_MODELS:
                key = 'h1' if h == 1 else 'v2'
                if key not in lgb_cache:
                    model = self._get_lgbm_h1() if key == 'h1' else self._get_lgbm_v2()
                    lgb_cache[key] = model.candidates(raw, ts)
                p = lgb_cache[key].get(str(h), {}).get(m)
                if p is not None:
                    predictions[(m, h)] = normalize_mass(p)
        # Neural models are evaluated once, only for horizons routed to them.
        transformer_h = tuple(h for h in HORIZONS if routes[h] == 'transformer')
        if transformer_h:
            probs = transformer_many(raw, [ts], self._get_transformer(), horizons=transformer_h)[0]
            for i, h in enumerate(transformer_h):
                if np.isfinite(probs[i]).all():
                    predictions[('transformer', h)] = normalize_mass(probs[i])
        chronos_h = tuple(h for h in HORIZONS if routes[h] == 'chronos')
        if chronos_h:
            probs = chronos_many(raw, [ts], horizons=chronos_h, chunk_size=1)[0]
            for i, h in enumerate(chronos_h):
                if np.isfinite(probs[i]).all():
                    temp = self.policy['horizons'][str(h)]['chronos_temperature']
                    predictions[('chronos', h)] = apply_temperature(probs[i], temp)

        result = {}
        for h in HORIZONS:
            m = routes[h]
            p = predictions.get((m, h))
            if p is None:
                raise ValueError(f'Selected {m} model unavailable for {h}h at {ts}')
            entry = self.policy['horizons'][str(h)]
            target, bin_start, bin_end = target_bin(ts, h)
            summary = summarize_mass(p, thresholds=entry['thresholds'])
            summary.update(
                model=m,
                issue_time=ts.isoformat() + '+00:00',
                target_time=target.isoformat() + '+00:00',
                kp_bin_start=bin_start.isoformat() + '+00:00',
                kp_bin_end=bin_end.isoformat() + '+00:00',
                target_lag_hours=int(h),
                observation_lag_hours=OBSERVATION_LAG_HOURS,
                kp_publication_delay_hours=KP_PUBLICATION_DELAY_HOURS,
                thresholds=entry['thresholds'],
                probability_status='validation_selected_archive_research',
            )
            result[h] = summary
        return result
