"""Causal physical features on an exact hourly UTC issue-time grid."""
from __future__ import annotations

import numpy as np
import pandas as pd

from swxlib.dataset import hourly_grid, causal_hourly_features, completed_kp_proxy

BASE = ('speed', 'density', 'bt', 'bz_gsm', 'by_gsm', 'dst', 'kp_available', 'newell_log', 'epsilon_log', 'dynamic_pressure_npa', 'viscous_log', 'bz_south_abs')
ROLL = ('speed', 'density', 'bz_gsm', 'dst', 'newell_log', 'dynamic_pressure_npa', 'kp_available')


class StormFeatures:
    def __init__(self, config):
        self.config = config

    def compute(self, raw: pd.DataFrame) -> pd.DataFrame:
        raw = hourly_grid(raw)
        if 'kp' not in raw:
            raw['kp'] = np.nan
        cov = causal_hourly_features(raw, with_coupling=True, observation_lag_hours=self.config.observation_lag_hours)
        cov['kp_available'] = completed_kp_proxy(raw, publication_delay_hours=self.config.kp_publication_delay_hours)
        cov['newell_log'] = np.log1p(cov['newell'])
        cov['epsilon_log'] = np.log1p(cov['epsilon'])
        cov['viscous_log'] = np.log1p(cov['viscous_term'])
        features = {name: cov[name] for name in BASE}
        for name in ('speed', 'bz_gsm', 'dst', 'dynamic_pressure_npa'):
            for lag in (1, 3, 6):
                features[f'{name}_delta_{lag}h'] = cov[name].diff(lag)
        south = cov['bz_south_abs']
        south_indicator = (cov['bz_gsm'] < -5.0).astype(float).where(cov['bz_gsm'].notna())
        for width in (3, 6, 12, 24):
            features[f'southward_bz_integral_{width}h'] = south.rolling(width, min_periods=width).sum()
            features[f'southward_bz_duration_{width}h'] = south_indicator.rolling(width, min_periods=width).sum()
            features[f'bz_min_{width}h'] = cov['bz_gsm'].rolling(width, min_periods=width).min()
        for name in ROLL:
            for width in (6, 24):
                rolling = cov[name].rolling(width, min_periods=max(2, int(np.ceil(width * 0.8))))
                features[f'{name}_mean_{width}h'] = rolling.mean()
                features[f'{name}_std_{width}h'] = rolling.std(ddof=0)
        wind = cov[['speed', 'bz_gsm']].notna().all(axis=1).astype(float)
        features['wind_coverage_24h'] = wind.rolling(24, min_periods=1).mean()
        features['density_spike_3h'] = cov['density'].rolling(3).max() / cov['density'].rolling(6).mean().replace(0, np.nan)
        features['vsw_south_bz'] = cov['speed'] * south
        if getattr(self.config, 'issue_phase_features', False):
            # Purely causal issue-clock features: they depend only on the
            # timestamp of the forecast issue, never on future observations.
            idx = raw.index
            horizons = tuple(getattr(self.config, 'prediction_horizons', (3,)) or (3,))
            horizon = int(horizons[0])
            delta = (idx + pd.Timedelta(hours=horizon)).floor('3h') - idx
            hours = (delta.total_seconds() / 3600.0).to_numpy()
            # The target bin is the 3-hour bin containing issue + horizon.
            # For horizon=3 its distance is 1/2/3 h; for horizon=6 it is
            # 4/5/6 h.  Shift by (horizon - 3) so issue_phase_1h/2h/3h keep
            # the same phase-within-the-3h-cycle meaning for any horizon.
            offset = horizon - 3
            for h in (1, 2, 3):
                features[f'issue_phase_{h}h'] = (np.isclose(hours, offset + h)).astype(float)
            hour = idx.hour.to_numpy(dtype=float)
            ang = 2.0 * np.pi * hour / 24.0
            features['utc_hour_sin'] = np.sin(ang)
            features['utc_hour_cos'] = np.cos(ang)
            features['utc_hour_2_sin'] = np.sin(2.0 * ang)
            features['utc_hour_2_cos'] = np.cos(2.0 * ang)
        out = pd.DataFrame(features, index=raw.index)
        return out.replace([np.inf, -np.inf], np.nan)

    def get_feature_columns(self) -> list[str]:
        index = pd.date_range('2000-01-01', periods=2, freq='h')
        return list(self.compute(pd.DataFrame({'kp': [0.0, 0.0]}, index=index)).columns)
