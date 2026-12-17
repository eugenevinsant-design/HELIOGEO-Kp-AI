"""Unified causal Chronos-2 Kp forecast with explicit timestamp semantics.

Forecast probabilities are uncalibrated estimates from predicted quantiles.
Old checkpoints and ensemble weights are intentionally not loaded until
validated against the revised data contract.
"""
from __future__ import annotations

from functools import lru_cache
import numpy as np
import pandas as pd

from .dataset import load_hourly_frame, hourly_grid, causal_hourly_features

HORIZONS = (3, 6, 10, 24)
CONTEXT = 512
MAX_STEPS = 24
MODEL = 'autogluon/chronos-2'
QUANTILE_LEVELS = tuple(round(i * .05, 2) for i in range(1, 20))
COVARIATES = ('bz_gsm', 'speed', 'density', 'bz_roll3', 'dvsw')
QUIET_MAX, ACTIVE_MAX, STRONG_MIN = 4., 5., 7.
G_LEVELS = {5: 'G1', 6: 'G2', 7: 'G3', 8: 'G4', 9: 'G5'}
HORIZON_DECAY = {3: 1., 6: .9, 10: .75, 24: .5}
MEDIAN_INDEX = 10


def _snap(kp):
    if not np.isfinite(kp):
        raise ValueError('Nonfinite Kp prediction')
    return float(np.clip(np.round(kp * 3) / 3, 0, 9))


def _g_level(kp):
    kp = _snap(kp)
    return G_LEVELS.get(int(np.floor(kp))) if kp >= 5 else None


def _to_class(kp):
    if not np.isfinite(kp):
        raise ValueError('Unknown Kp cannot be classified')
    return 0 if kp < 4 else 1 if kp < 5 else 2


def _number(value):
    return float(value) if np.isfinite(value) else None


def _iso(ts):
    return pd.Timestamp(ts).tz_localize('UTC').isoformat()


def driver_quantile(last_bz, last_vsw, last_dvsw, *, horizon=3, bz_trend=0.):
    """Legacy physical heuristic expressed in probability space, not indices."""
    bz, v, dv = [float(x) if x is not None else np.nan for x in (last_bz, last_vsw, last_dvsw)]
    if bz < -20 or v > 800:
        level, base = 'extreme', .90
    elif bz < -10 or v > 700 or dv > 100:
        level, base = 'strong', .90
    elif bz < -5 or v > 600 or dv > 50:
        level, base = 'moderate', .80
    elif not (np.isfinite(bz) and np.isfinite(v)):
        level, base = 'unknown', .50
    else:
        level, base = 'weak', .50
    decay = HORIZON_DECAY.get(horizon, .5)
    if level in ('strong', 'extreme') and bz_trend is not None and bz_trend > 0:
        decay *= .8
    return level, .5 + (base - .5) * decay


def _driver_strength(last_bz, last_vsw, last_dvsw, *, horizon=3, bz_trend=0.):
    """Compatibility helper for legacy 21-point evaluation scripts."""
    level, q = driver_quantile(last_bz, last_vsw, last_dvsw, horizon=horizon, bz_trend=bz_trend)
    return level, int(round(q * 20))


def _validated_quantiles(levels, values):
    q, x = np.asarray(levels, dtype=float), np.asarray(values, dtype=float)
    if q.ndim != 1 or x.shape != q.shape or len(q) < 2:
        raise ValueError('At least two quantiles are required for probabilities')
    if not np.isfinite(q).all() or not np.isfinite(x).all() or not ((q > 0) & (q < 1)).all():
        raise ValueError('Invalid quantiles')
    order = np.argsort(q)
    q = q[order]
    if not (np.diff(q) > 0).all():
        raise ValueError('Duplicate quantile levels')
    # Monotone rearrangement repairs crossing model quantiles.
    return q, np.clip(np.sort(x[order]), 0, 9)


def _cdf_below(q, x, threshold):
    """P(X < threshold) under a piecewise-linear quantile function.

    Unobserved tails are approximated as constant at the outer quantiles.
    Equal quantiles correctly retain their probability mass.
    """
    i = int(np.searchsorted(x, threshold, side='left'))
    if i == 0:
        return 0.
    if i == len(x):
        return 1.
    return float(q[i-1] + (threshold-x[i-1]) / (x[i]-x[i-1]) * (q[i]-q[i-1]))


def summarize_quantiles(levels, values, point_quantile=.5):
    q, x = _validated_quantiles(levels, values)
    c4, c5, c7 = [_cdf_below(q, x, t) for t in (4., 5., 7.)]
    probs = np.clip(np.array([c4, c5-c4, 1-c5]), 0, 1)
    probs /= probs.sum()
    return {'kp': _snap(np.interp(point_quantile, q, x)), 'kp_median': _snap(np.interp(.5, q, x)), 'q05': float(np.interp(.05, q, x)), 'q95': float(np.interp(.95, q, x)), 'p_quiet': float(probs[0]), 'p_active': float(probs[1]), 'p_storm': float(probs[2]), 'p_strong': float(np.clip(1-c7, 0, probs[2])), 'point_quantile': float(point_quantile)}


def _probs_from_quantiles(q, q_index=10):
    """Compatibility helper for old scripts; prefer summarize_quantiles."""
    q = np.asarray(q, dtype=float)
    levels = np.linspace(.05, .95, len(q))
    j = int(np.clip(q_index, 0, len(q)-1))
    p = summarize_quantiles(levels, q, levels[j])
    return tuple(p[k] for k in ('kp', 'p_quiet', 'p_active', 'p_storm', 'p_strong'))


@lru_cache(maxsize=1)
def _load_pipeline():
    import torch
    from chronos import Chronos2Pipeline
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = Chronos2Pipeline.from_pretrained(MODEL, device_map=device, torch_dtype=torch.float32)
    return model, device


def _load_frame(years, data_dir='data'):
    return load_hourly_frame(years, data_dir=data_dir)


def prepare_context(frame, when, *, context_length=CONTEXT, frame_kind='auto', kp_delay_hours=1, max_kp_age_hours=72):
    """Return 512 issue-aligned rows and quality information, with no future data.

    Raw frames have left-labeled hourly averages. Prepared frames contain
    already shifted physical features (build_kp_dataset adds kp_available).
    Archived Kp bins are used only after nominal closure plus assumed delay.
    """
    if context_length < 4 or kp_delay_hours < 0:
        raise ValueError('Invalid context length or Kp publication delay')
    ts = pd.Timestamp(when)
    if ts.tzinfo is not None:
        ts = ts.tz_convert('UTC').tz_localize(None)
    if ts != ts.floor('h'):
        raise ValueError('Issue time must be an exact UTC hour')
    full = hourly_grid(frame)
    if ts not in full.index:
        raise ValueError('Requested issue time outside the available frame')
    raw = full.loc[:ts]
    start = ts - pd.Timedelta(hours=context_length-1)
    if raw.index.min() > start:
        raise ValueError(f'Need {context_length} consecutive hourly timestamps')
    if 'kp' not in raw:
        raise ValueError('Missing Kp history')
    if frame_kind == 'auto':
        frame_kind = 'prepared' if 'kp_available' in raw else 'raw'
    if frame_kind == 'raw':
        wind = causal_hourly_features(raw)
    elif frame_kind == 'prepared':
        wind = raw.reindex(columns=['bz_gsm', 'speed', 'density']).copy()
    else:
        raise ValueError('Unknown frame_kind')
    wind['bz_roll3'] = wind['bz_gsm'].rolling(3, min_periods=3).mean()
    wind['dvsw'] = wind['speed'].diff()
    target = pd.to_numeric(raw['kp'], errors='coerce')
    available_at = raw.index.floor('3h') + pd.Timedelta(hours=3+kp_delay_hours)
    target = target.where((available_at <= ts) & target.between(0, 9))
    idx = pd.date_range(start, ts, freq='h')
    known = target.reindex(idx)
    valid = known.dropna()
    if len(valid) < context_length * .5:
        raise ValueError('Insufficient completed Kp observations in the context')
    age = float((ts - valid.index[-1]) / pd.Timedelta(hours=1))
    if max_kp_age_hours is not None and age > max_kp_age_hours:
        raise ValueError(f'Kp context stale: {age:.0f} hours since last usable bin')
    context = pd.DataFrame({'item_id': 'kp_forecast', 'timestamp': idx, 'target': known.to_numpy(dtype=np.float32)})
    use = []
    missing = []
    for col in COVARIATES:
        values = pd.to_numeric(wind[col].reindex(idx), errors='coerce').replace([np.inf, -np.inf], np.nan)
        if values.notna().any():
            context[col] = values.to_numpy(dtype=np.float32)
            use.append(col)
        else:
            missing.append(col)
    current = wind.reindex(idx)
    last_bz = _number(current['bz_gsm'].iloc[-1])
    last_v = _number(current['speed'].iloc[-1])
    dv = _number(current['dvsw'].iloc[-1])
    trend = _number(current['bz_gsm'].iloc[-1] - current['bz_gsm'].iloc[-4])
    level, _ = driver_quantile(last_bz, last_v, dv, bz_trend=trend)
    driver = {'bz_gsm': last_bz, 'vsw': last_v, 'dvsw': dv, 'bz_trend_3h': trend, 'strength': level, 'alert': level == 'extreme'}
    quality = {'frame_kind': frame_kind, 'kp_semantics': 'completed_archive_proxy', 'assumed_kp_delay_hours': kp_delay_hours, 'kp_age_hours': age, 'kp_coverage': float(known.notna().mean()), 'wind_coverage': float(current[['bz_gsm','speed','density']].notna().all(axis=1).mean()), 'latest_wind_complete': bool(current[['bz_gsm','speed','density']].iloc[-1].notna().all()), 'covariates_used': use, 'covariates_unavailable': missing}
    quality['degraded'] = bool(age > 6 or not quality['latest_wind_complete'] or quality['wind_coverage'] < .8)
    return ts, context, driver, quality


def _quantile_columns(pred):
    found = {}
    for col in pred.columns:
        try:
            q = float(col)
        except (ValueError, TypeError):
            continue
        if 0 < q < 1:
            if q in found:
                raise ValueError('Duplicate quantile columns')
            found[q] = col
    levels = sorted(found)
    if len(levels) < 2:
        raise ValueError('Probabilistic forecast is missing quantile columns')
    return levels, [found[q] for q in levels]


def forecast_kp(when, *, years=None, data_dir='data', frame=None, frame_kind='auto', horizons=HORIZONS, point_mode='median', pipeline=None):
    """Forecast Kp(t+h). All horizons are matched by exact UTC timestamps."""
    horizons = tuple(horizons)
    if not horizons or any(not isinstance(h, int) or h <= 0 for h in horizons) or len(set(horizons)) != len(horizons):
        raise ValueError('Horizons must be distinct positive integer hours')
    if point_mode not in ('median', 'hybrid'):
        raise ValueError('Unknown point forecast mode')
    if frame is None:
        frame = _load_frame(tuple(years) if years is not None else tuple(range(2014, 2027)), data_dir=data_dir)
        frame_kind = 'raw'
    ts, context, driver, quality = prepare_context(frame, when, frame_kind=frame_kind)
    if pipeline is None:
        pipe, device = _load_pipeline()
        model_name = MODEL
    else:
        pipe, device, model_name = pipeline, 'injected', 'injected_pipeline'
    pred = pipe.predict_df(context, prediction_length=max(horizons), quantile_levels=list(QUANTILE_LEVELS), target='target', timestamp_column='timestamp', id_column='item_id')
    if 'target_name' in pred:
        pred = pred.loc[pred['target_name'] == 'target']
    if 'item_id' in pred:
        pred = pred.loc[pred['item_id'] == 'kp_forecast']
    pred = pred.copy()
    pred.index = pd.to_datetime(pred['timestamp'], utc=True).dt.tz_localize(None)
    if not pred.index.is_unique:
        raise ValueError('Duplicate forecast timestamps')
    levels, cols = _quantile_columns(pred)
    result = {}
    for h in horizons:
        target_time = ts + pd.Timedelta(hours=h)
        if target_time not in pred.index:
            raise ValueError(f'Model returned no prediction for {target_time}')
        _, risk_q = driver_quantile(driver['bz_gsm'], driver['vsw'], driver['dvsw'], horizon=h, bz_trend=driver['bz_trend_3h'])
        values = pred.loc[target_time, cols].to_numpy(dtype=float)
        summary = summarize_quantiles(levels, values, risk_q if point_mode == 'hybrid' else .5)
        summary['kp_risk_quantile'] = summarize_quantiles(levels, values, risk_q)['kp']
        summary['risk_quantile_level'] = risk_q
        summary['g_level'] = _g_level(summary['kp'])
        summary['target_time'] = _iso(target_time)
        summary['model'] = model_name
        summary['probability_status'] = 'uncalibrated_quantile_cdf'
        result[str(h)] = summary
    return {'when': _iso(ts), 'device': device, 'model': model_name, 'point_mode': point_mode, 'driver': driver, 'quality': quality, 'horizons': result}
