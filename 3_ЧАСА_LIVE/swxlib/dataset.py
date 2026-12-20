"""OMNI2 hourly archive and leakage-aware feature construction.

Raw archive timestamps label STARTS of UTC observation intervals. Modeling
rows label forecast issue times. Only completed hourly observations enter
features by default. Archived indices remain retrospective proxies for
operational products; real publication latency must be modeled separately.

Format: https://omniweb.gsfc.nasa.gov/html/ow_data.html
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

OMNI_COLS = {
    'bt': (8, 999.9),
    'bx_gse': (12, 999.9),
    'by_gse': (13, 999.9),
    'bz_gse': (14, 999.9),
    'by_gsm': (15, 999.9),
    'bz_gsm': (16, 999.9),
    'density': (23, 999.9),
    'speed': (24, 9999.0),
    'alpha_ratio': (27, 9.999),
    'pressure_omni_npa': (28, 99.99),
    'kp10': (38, 99.0),
    'sunspot_number_raw': (39, 999.0),
    'dst': (40, 99999.0),
    'solar_flux_f107_raw': (50, 999.9),
}
COVARIATES = ['speed', 'density', 'bz_gsm', 'by_gse', 'bx_gse', 'bt', 'dst', 'by_gsm']
TARGET = 'kp'
# OMNI encodes thirds as integer values rounded to tenths (0, 3, 7, ...).
KP_CODE_MAP = {round(i * 10 / 3): i / 3 for i in range(28)}


def _to_float(tok: str, limit: float):
    try:
        v = float(tok)
    except (ValueError, TypeError):
        return None
    if not math.isfinite(v) or abs(v) >= limit:
        return None
    return v


def load_omni_year(path: str | Path) -> pd.DataFrame:
    """Read raw OMNI2 records; naive index explicitly represents UTC."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    rows = []
    with path.open(encoding='ascii', errors='replace') as source:
        for line in source:
            parts = line.split()
            if len(parts) < 42:
                continue
            try:
                year, doy, hour = map(int, parts[:3])
                if not 0 <= hour <= 23 or not 1 <= doy <= 366:
                    continue
                timestamp = pd.Timestamp(year=year, month=1, day=1, hour=hour) + pd.Timedelta(days=doy - 1)
                if timestamp.year != year:
                    continue
            except (ValueError, OverflowError):
                continue
            rec = {'time': timestamp}
            for name, (idx, limit) in OMNI_COLS.items():
                rec[name] = _to_float(parts[idx], limit) if idx < len(parts) else None
            rows.append(rec)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).set_index('time').sort_index()
    if not df.index.is_unique:
        raise ValueError(f'Duplicate OMNI timestamps: {path}')
    df['kp'] = df.pop('kp10').map(KP_CODE_MAP)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce').astype(float)
    for col in ('bt', 'density', 'alpha_ratio', 'pressure_omni_npa', 'sunspot_number_raw', 'solar_flux_f107_raw'):
        df[col] = df[col].where(df[col] >= 0)
    df['speed'] = df['speed'].where(df['speed'] > 0)
    return df


def hourly_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Reindex without interpolation; a missing hour stays missing."""
    if df.empty:
        raise ValueError('Empty hourly frame')
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError('Expected DatetimeIndex')
    df = df.sort_index().copy()
    if df.index.tz is not None:
        df.index = df.index.tz_convert('UTC').tz_localize(None)
    if not df.index.is_unique or not (df.index == df.index.floor('h')).all():
        raise ValueError('Hourly frame needs unique hour-aligned timestamps')
    return df.reindex(pd.date_range(df.index.min(), df.index.max(), freq='h', name='time'))


def load_hourly_frame(years, *, data_dir: str | Path = 'data', strict: bool = False) -> pd.DataFrame:
    """Load a regular archive without dropping a live tail or constructing targets."""
    root = Path(data_dir) / 'omni'
    frames, missing = [], []
    for year in sorted(set(years)):
        frame = load_omni_year(root / f'omni2_{year}.dat')
        if frame.empty:
            missing.append(year)
        else:
            frames.append(frame)
    if not frames or (strict and missing):
        raise FileNotFoundError(f'OMNI2 data unavailable; missing years: {missing}')
    if missing:
        warnings.warn(f'OMNI2 years unavailable: {missing}', RuntimeWarning, stacklevel=2)
    return hourly_grid(pd.concat(frames))


def completed_kp_proxy(raw: pd.DataFrame, *, publication_delay_hours: int = 1) -> pd.Series:
    """Last completed 3h Kp bin with an assumed publication delay.

    Retrospective proxy only, not a reconstruction of actual SWPC publication.
    Never uses the finished value of the 3h bin currently being observed.
    """
    if publication_delay_hours < 0:
        raise ValueError('Negative publication delay')
    closed = raw['kp'].shift(1).where(raw.index.hour % 3 == 0)
    return closed.ffill(limit=2).shift(publication_delay_hours).rename('kp_available')


def causal_hourly_features(raw: pd.DataFrame, *, with_coupling: bool = False, observation_lag_hours: int = 1) -> pd.DataFrame:
    """Available solar-wind features at issue time on a full hourly grid."""
    if observation_lag_hours < 1:
        raise ValueError('OMNI hourly observations close one hour after their timestamp')
    raw = hourly_grid(raw)
    cols = list(COVARIATES)
    for name in cols:
        if name not in raw:
            raw[name] = np.nan
    if with_coupling:
        from .coupling import add_coupling
        raw = add_coupling(raw)
        cols += ['epsilon', 'newell', 'dynamic_pressure_npa', 'viscous_term', 'bz_south_abs']
    return raw[cols].shift(observation_lag_hours)


def build_kp_dataset(years, *, data_dir: str | Path = 'data', horizons: tuple[int, ...] = (3, 6, 10, 24), lags: range | None = range(0, 25), min_fill: float = 0.95, with_coupling: bool = False, fit_end=None, require_targets: bool = True, drop_missing_covariates: bool = False, observation_lag_hours: int = 1) -> pd.DataFrame:
    """Create forecast targets and causal hourly lags.

    The column kp is verification truth at the issue timestamp, not a feature.
    kp_tH is truth in the Kp bin containing issue time + H hours.
    kp_available is an archive proxy for a previously completed Kp bin.
    Feature selection is fixed unless an explicit training-only fit_end is given.
    """
    horizons = tuple(horizons)
    if not horizons or any(not isinstance(h, int) or h <= 0 for h in horizons) or len(set(horizons)) != len(horizons):
        raise ValueError('Horizons must be distinct positive integer hours')
    if not 0 <= min_fill <= 1:
        raise ValueError('min_fill outside [0,1]')
    raw = load_hourly_frame(years, data_dir=data_dir)
    cov = causal_hourly_features(raw, with_coupling=with_coupling, observation_lag_hours=observation_lag_hours)
    if fit_end is not None:
        cutoff = pd.Timestamp(fit_end)
        if cutoff.tzinfo is not None:
            cutoff = cutoff.tz_convert('UTC').tz_localize(None)
        train = cov.loc[cov.index < cutoff]
        if train.empty:
            raise ValueError('No training data before fit_end')
        cov = cov.loc[:, train.notna().mean() >= min_fill]
    keep = list(cov.columns)
    if not keep:
        raise ValueError('No usable covariates')
    out = pd.concat([raw[['kp']], cov, completed_kp_proxy(raw)], axis=1)
    for h in horizons:
        out[f'kp_t{h}'] = raw['kp'].shift(-h)
    if lags is not None:
        lags = tuple(lags)
        if any(not isinstance(k, int) or k < 0 for k in lags) or len(set(lags)) != len(lags):
            raise ValueError('Lags must be distinct nonnegative integer hours')
        lagged = {f'{c}_lag{k}': cov[c].shift(k) for c in keep for k in lags}
        out = pd.concat([out, pd.DataFrame(lagged, index=out.index)], axis=1)
    if require_targets:
        out = out.dropna(subset=[f'kp_t{h}' for h in horizons])
    if drop_missing_covariates:
        out = out.dropna(subset=keep)
    return out


def split_time(df: pd.DataFrame, *, test_year: int, val_year: int | None = None):
    """Chronological split; purge rows whose future Kp bins cross a boundary."""
    if val_year is None:
        val_year = test_year - 1
    if val_year >= test_year:
        raise ValueError('Validation must precede test')
    if not isinstance(df.index, pd.DatetimeIndex) or not df.index.is_unique:
        raise ValueError('Expected unique DatetimeIndex')
    target_cols = [c for c in df.columns if c.startswith('kp_t') and c[4:].isdigit()]
    if not target_cols:
        raise ValueError('No kp_tH target columns')
    feature_cols = [c for c in df.columns if c != TARGET and not c.startswith('kp_t')]
    max_h = max(int(c[4:]) for c in target_cols)
    idx = df.index
    tz = idx.tz
    val_start = pd.Timestamp(f'{val_year}-01-01', tz=tz)
    test_start = pd.Timestamp(f'{test_year}-01-01', tz=tz)
    test_end = pd.Timestamp(f'{test_year + 1}-01-01', tz=tz)
    target_end = (idx + pd.Timedelta(hours=max_h)).floor('3h') + pd.Timedelta(hours=3)
    complete = df[target_cols].notna().all(axis=1).to_numpy()
    masks = {
        'train': (idx < val_start) & (target_end <= val_start) & complete,
        'val': (idx >= val_start) & (idx < test_start) & (target_end <= test_start) & complete,
        'test': (idx >= test_start) & (idx < test_end) & (target_end <= test_end) & complete,
    }
    result = {'features': feature_cols, 'targets': target_cols}
    for name, mask in masks.items():
        section = df.loc[mask]
        result[name] = (section[feature_cols], section[target_cols])
    return result
