"""Deterministic regression tests for HELIOGEO data and physical contracts.

Run from repository root: python -m scripts.check_leakage
Tests require numpy and pandas, no GPU or network.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from swxlib.coupling import add_coupling, newell_coupling, dynamic_pressure_npa, viscous_term
from swxlib.dataset import build_kp_dataset, load_omni_year, split_time, completed_kp_proxy
from swxlib.feature_engineering import add_solar_features


def omni_row(ts, speed=400, kp_code=30, by=4, bz=-5):
    parts = ['0'] * 56
    values = {0: ts.year, 1: ts.dayofyear, 2: ts.hour, 8: 8, 12: 1, 13: 20, 15: by, 16: bz, 23: 5, 24: speed, 27: 0.04, 28: 2, 38: kp_code, 39: 100, 40: -20, 50: 120}
    for i, value in values.items():
        parts[i] = str(value)
    return ' '.join(parts)


class PhysicalContracts(unittest.TestCase):
    def test_clock_angle_north_and_south(self):
        north = float(newell_coupling(400, 0, 5))
        south = float(newell_coupling(400, 0, -5))
        self.assertAlmostEqual(north, 0.0)
        self.assertAlmostEqual(south, 400 ** (4/3) * 5 ** (2/3))
        self.assertTrue(np.isnan(newell_coupling(-400, 0, -5)))

    def test_gsm_not_gse(self):
        df = pd.DataFrame({'speed': [400], 'density': [5], 'bt': [10], 'by_gse': [200], 'by_gsm': [0], 'bz_gsm': [-5]})
        self.assertAlmostEqual(add_coupling(df)['newell'].iloc[0], float(newell_coupling(400, 0, -5)))
        self.assertTrue(np.isnan(add_coupling(df.drop(columns=['by_gsm']))['newell'].iloc[0]))

    def test_pressure_and_viscous(self):
        self.assertAlmostEqual(float(dynamic_pressure_npa(400, 5)), 1.338097538952)
        self.assertAlmostEqual(float(viscous_term(400, 5)), np.sqrt(5) * 400 ** 2)
        self.assertTrue(np.isnan(dynamic_pressure_npa(400, -1)))


class TemporalContracts(unittest.TestCase):
    def test_parse_kp_and_gap(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'omni'
            root.mkdir()
            start = pd.Timestamp('2024-01-01')
            path = root / 'omni2_2024.dat'
            path.write_text('\n'.join(omni_row(start + pd.Timedelta(hours=h), speed=400+h, kp_code=99 if h == 0 else 37) for h in range(12) if h != 4), encoding='ascii')
            raw = load_omni_year(path)
            self.assertTrue(np.isnan(raw['kp'].iloc[0]))
            self.assertAlmostEqual(raw['kp'].iloc[1], 11/3)
            self.assertEqual(raw['by_gsm'].iloc[0], 4)
            frame = build_kp_dataset([2024], data_dir=temp, horizons=(3,), lags=range(2), require_targets=False)
            self.assertEqual(len(frame), 12)
            self.assertEqual(frame.loc[start + pd.Timedelta(hours=3), 'speed_lag0'], 402)
            self.assertEqual(frame.loc[start + pd.Timedelta(hours=3), 'speed_lag1'], 401)
            self.assertTrue(np.isnan(frame.loc[start + pd.Timedelta(hours=5), 'speed_lag0']))
            self.assertTrue(np.isnan(frame.loc[start + pd.Timedelta(hours=1), 'kp_t3']))

    def test_completed_kp(self):
        idx = pd.date_range('2024-01-01', periods=9, freq='h')
        raw = pd.DataFrame({'kp': [2,2,2,7,7,7,3,3,3]}, index=idx)
        result = completed_kp_proxy(raw, publication_delay_hours=0)
        self.assertTrue(np.isnan(result.iloc[2]))
        self.assertEqual(result.iloc[3], 2)
        self.assertEqual(result.iloc[5], 2)
        self.assertEqual(result.iloc[6], 7)

    def test_split_target_purge(self):
        idx = pd.date_range('2022-12-29', '2024-01-03', freq='h')
        df = pd.DataFrame({'speed': 400., 'kp': 2., 'kp_t24': 2.}, index=idx)
        split = split_time(df, test_year=2024, val_year=2023)
        for key, boundary in [('train', '2023-01-01'), ('val', '2024-01-01')]:
            x, y = split[key]
            end = (x.index + pd.Timedelta(hours=24)).floor('3h') + pd.Timedelta(hours=3)
            self.assertTrue((end <= pd.Timestamp(boundary)).all())
            self.assertEqual(list(x.columns), ['speed'])
            self.assertEqual(list(y.columns), ['kp_t24'])

    def test_solar_publication_delay(self):
        idx = pd.date_range('2024-01-01', periods=80, freq='h', tz='UTC')
        df = pd.DataFrame({'speed': 400., 'density': 5., 'bt': 8., 'by_gsm': 2., 'bz_gsm': -5.}, index=idx)
        daily = pd.DataFrame({'sunspot_number': [100, 180], 'solar_flux_f107': [120, 220]}, index=pd.to_datetime(['2024-01-01', '2024-01-02']))
        features = add_solar_features(df, solar_data=daily, publication_delay_days=2)
        self.assertTrue(np.isnan(features.loc['2024-01-02 12:00', 'solar_flux_f107']))
        self.assertEqual(features.loc['2024-01-03 00:00', 'solar_flux_f107'], 120)
        self.assertEqual(features.loc['2024-01-04 00:00', 'solar_flux_f107'], 220)
        earlier = add_solar_features(df.iloc[:49], solar_data=daily, publication_delay_days=2)
        self.assertEqual(earlier['solar_flux_f107'].iloc[-1], features['solar_flux_f107'].iloc[48])


if __name__ == '__main__':
    unittest.main(verbosity=2)
