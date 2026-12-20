"""Physical solar-wind coupling functions. IMF inputs must be in GSM.

Speed: km/s; magnetic field: nT; proton density: cm^-3.
Missing or physically invalid inputs propagate as NaN.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _array(value):
    return np.asarray(value, dtype=float)


def _nonnegative(value):
    a = _array(value)
    return np.where(np.isfinite(a) & (a >= 0), a, np.nan)


def _speed(value):
    a = _array(value)
    return np.where(np.isfinite(a) & (a > 0), a, np.nan)


def clock_angle_sin_half(by, bz):
    """sin(theta/2), with theta in [0, pi] for GSM coordinates."""
    by, bz = _array(by), _array(bz)
    result = np.sin(np.arctan2(np.abs(by), bz) / 2.0)
    return np.where(np.isfinite(by) & np.isfinite(bz), result, np.nan)


def akasofu_epsilon(speed, bt, by, bz):
    """Unscaled Akasofu coupling proxy, not SI power."""
    return _speed(speed) * _nonnegative(bt) ** 2 * clock_angle_sin_half(by, bz) ** 4


def newell_coupling(speed, by, bz):
    """Unnormalized Newell dPhi/dt in the conventional input units."""
    by, bz = _array(by), _array(bz)
    transverse = np.hypot(by, bz)
    return _speed(speed) ** (4.0 / 3.0) * transverse ** (2.0 / 3.0) * clock_angle_sin_half(by, bz) ** (8.0 / 3.0)


def dynamic_pressure_npa(speed, density, alpha_ratio=0.0):
    """Proton dynamic pressure, optionally including alpha-particle mass."""
    return 1.67262192369e-6 * _nonnegative(density) * _speed(speed) ** 2 * (1.0 + 4.0 * _nonnegative(alpha_ratio))


def viscous_term(speed, density):
    """Viscous coupling proxy sqrt(n)*v^2, without normalization."""
    return np.sqrt(_nonnegative(density)) * _speed(speed) ** 2


def southward_bz(bz):
    bz = _array(bz)
    return np.where(np.isfinite(bz), np.maximum(-bz, 0.0), np.nan)


def add_coupling(df: pd.DataFrame) -> pd.DataFrame:
    """Add consistent physical channels without substituting GSE for GSM.

    Missing GSM or total-field data produce NaN in the affected channels.
    No fake quiet-wind defaults are inserted.
    """
    out = df.copy()
    def col(name):
        if name not in out.columns:
            return np.full(len(out), np.nan)
        return pd.to_numeric(out[name], errors='coerce').to_numpy(dtype=float)
    v, n, bt = col('speed'), col('density'), col('bt')
    by, bz = col('by_gsm'), col('bz_gsm')
    with np.errstate(invalid='ignore', over='ignore'):
        out['epsilon'] = akasofu_epsilon(v, bt, by, bz)
        out['newell'] = newell_coupling(v, by, bz)
        out['dynamic_pressure_npa'] = dynamic_pressure_npa(v, n)
        out['viscous_term'] = viscous_term(v, n)
        out['bz_south_abs'] = southward_bz(bz)
    names = ['epsilon', 'newell', 'dynamic_pressure_npa', 'viscous_term', 'bz_south_abs']
    out[names] = out[names].replace([np.inf, -np.inf], np.nan)
    return out
