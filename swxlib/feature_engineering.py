"""Causal solar context and physical covariates.

Daily solar indices are real archival measurements, not synthetic features.
A configurable two-day delay is a conservative availability assumption; a
revision-aware historical replay should use actual publication timestamps.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from .coupling import add_coupling
from .dataset import load_omni_year

SOLAR_FEATURES_DIR = Path('data/solar_features')
SOLAR_COLUMNS = ['sunspot_number', 'solar_flux_f107']


def _utc_naive(index):
    idx = pd.DatetimeIndex(index)
    return idx.tz_convert('UTC').tz_localize(None) if idx.tz is not None else idx


def _carrington_rotation(timestamp: pd.Timestamp) -> float:
    """Deterministic synodic rotation phase proxy, with fractional day."""
    ts = pd.Timestamp(timestamp)
    if ts.tzinfo is not None:
        ts = ts.tz_convert('UTC').tz_localize(None)
    return float(((ts - pd.Timestamp('1853-11-09')).total_seconds() / (86400 * 27.2753) % 1.0) * 360.0)


def _daily_solar(raw: pd.DataFrame) -> pd.DataFrame:
    out = raw.copy()
    out.index = _utc_naive(out.index).normalize()
    out = out.rename(columns={'sunspot_number_raw': 'sunspot_number', 'solar_flux_f107_raw': 'solar_flux_f107'})
    out = out.reindex(columns=SOLAR_COLUMNS)
    out = out.apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    out = out.where(out >= 0)
    if not out.empty:
        out = out.groupby(level=0).last().sort_index().asfreq('D')
    return out


def load_historical_solar_data(data_dir: str | Path = 'data', *, years=None) -> pd.DataFrame | None:
    """Extract actual daily solar indices from existing local OMNI2 files."""
    root = Path(data_dir) / 'omni'
    paths = sorted(root.glob('omni2_*.dat')) if years is None else [root / f'omni2_{y}.dat' for y in sorted(set(years))]
    daily = []
    for path in paths:
        frame = load_omni_year(path)
        if not frame.empty:
            daily.append(_daily_solar(frame[['sunspot_number_raw', 'solar_flux_f107_raw']]))
    if not daily:
        return None
    return _daily_solar(pd.concat(daily))


def _solar_wind_coupling(df: pd.DataFrame) -> pd.DataFrame:
    out = add_coupling(df)
    out['newell_dphi_dt'] = np.log1p(out['newell'])
    out['akasofu_epsilon'] = np.log1p(out['epsilon'])
    return out


def add_solar_features(df: pd.DataFrame, *, solar_data: pd.DataFrame | None = None, data_dir: str | Path = 'data', publication_delay_days: int = 2) -> pd.DataFrame:
    """Add daily solar indices as of issue time and canonical coupling channels.

    Unknown observations stay missing. The legacy solar_cycle_phase name is
    an activity proxy from trailing measured SSN, not a known cycle peak.
    """
    if publication_delay_days < 1:
        raise ValueError('Daily values cannot be known at start of their day')
    if not isinstance(df.index, pd.DatetimeIndex) or not df.index.is_unique or not df.index.is_monotonic_increasing:
        raise ValueError('Expected sorted unique DatetimeIndex')
    out = df.copy()
    index = _utc_naive(out.index)
    if solar_data is None:
        if {'sunspot_number_raw', 'solar_flux_f107_raw'}.issubset(out.columns):
            solar_data = out[['sunspot_number_raw', 'solar_flux_f107_raw']]
        elif len(index):
            solar_data = load_historical_solar_data(data_dir, years=range(index.min().year - 1, index.max().year + 1))
    if solar_data is not None and not solar_data.empty:
        daily = _daily_solar(solar_data)
        # Trailing activity, not a phase inferred from a future solar maximum.
        ssn_mean = daily['sunspot_number'].rolling(365, min_periods=90).mean()
        daily['solar_cycle_phase'] = 2 * (ssn_mean / 200).clip(0, 1) - 1
        daily['solar_cycle_trend'] = ssn_mean.diff(90)
        daily.index = daily.index + pd.Timedelta(days=publication_delay_days)
        aligned = daily.reindex(index.normalize())
        for col in aligned.columns:
            out[col] = aligned[col].to_numpy(dtype=float)
    else:
        for col in SOLAR_COLUMNS + ['solar_cycle_phase', 'solar_cycle_trend']:
            out[col] = np.nan
    out['solar_data_present'] = out[SOLAR_COLUMNS].notna().all(axis=1).astype(float)
    out['carrington_rotation'] = [_carrington_rotation(ts) for ts in index]
    radians = np.deg2rad(out['carrington_rotation'])
    out['carrington_sin'] = np.sin(radians)
    out['carrington_cos'] = np.cos(radians)
    out = _solar_wind_coupling(out)
    for lag in (1, 3, 6, 12):
        # Timestamp-aligned lag even if the caller's frame has gaps.
        for source, prefix in [('sunspot_number', 'sunspot'), ('solar_flux_f107', 'f107')]:
            s = pd.Series(out[source].to_numpy(), index=index)
            out[f'{prefix}_lag{lag}'] = s.reindex(index - pd.Timedelta(hours=lag)).to_numpy()
    # Prevent same-day raw indices leaking into a generic feature selector.
    return out.drop(columns=['sunspot_number_raw', 'solar_flux_f107_raw'], errors='ignore')
