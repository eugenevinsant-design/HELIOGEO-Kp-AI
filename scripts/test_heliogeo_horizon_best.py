"""Tests for per-horizon model selection, exact cache join and lag metadata."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from swxlib.horizon_best import (
    HORIZONS,
    MODELS,
    NEURAL_MODELS,
    LGBM_MODELS,
    SCHEMA,
    HorizonBestForecaster,
    load_split_data,
    select_best_model,
    target_bin,
)


def _mass(n, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.random((n, 28))
    return p / p.sum(axis=1, keepdims=True)


def _write_cache(path, times, horizons, names, truth, probability, metadata=None):
    payload = dict(
        issue_time=pd.DatetimeIndex(times).to_numpy(dtype='datetime64[ns]'),
        horizons=np.asarray(horizons),
        models=np.asarray(names),
        truth=np.asarray(truth, dtype=np.float32),
        probability=np.asarray(probability, dtype=np.float32),
    )
    if metadata is not None:
        payload['metadata'] = np.asarray(json.dumps(metadata, sort_keys=True))
    np.savez_compressed(path, **payload)


class HorizonBest(unittest.TestCase):
    def test_target_bin_boundaries(self):
        target, start, end = target_bin('2024-05-10 18:00', 3)
        self.assertEqual(target, pd.Timestamp('2024-05-10 21:00'))
        self.assertEqual(start, pd.Timestamp('2024-05-10 21:00'))
        self.assertEqual(end, pd.Timestamp('2024-05-11 00:00'))
        target, start, end = target_bin('2024-05-10 23:00', 1)
        self.assertEqual(target, pd.Timestamp('2024-05-11 00:00'))
        self.assertEqual(start, pd.Timestamp('2024-05-11 00:00'))
        self.assertEqual(end, pd.Timestamp('2024-05-11 03:00'))

    def test_selection_validation_only_and_tie_breaks(self):
        metrics = {
            'lgbm': {'kp_accuracy_0_5': 0.50, 'kp_mae': 0.80},
            'physics': {'kp_accuracy_0_5': 0.52, 'kp_mae': 0.85},
            'transition': {'kp_accuracy_0_5': 0.45, 'kp_mae': 0.95},
            'transformer': {'kp_accuracy_0_5': 0.51, 'kp_mae': 0.70},
            'chronos': {'kp_accuracy_0_5': 0.40, 'kp_mae': 0.95},
        }
        self.assertEqual(select_best_model(metrics), 'physics')
        tie_mae = {k: dict(v) for k, v in metrics.items()}
        tie_mae['lgbm']['kp_accuracy_0_5'] = 0.52
        tie_mae['lgbm']['kp_mae'] = 0.70
        tie_mae['physics']['kp_mae'] = 0.80
        self.assertEqual(select_best_model(tie_mae), 'lgbm')
        tie_simple = {k: {'kp_accuracy_0_5': 0.5, 'kp_mae': 0.8} for k in MODELS}
        self.assertEqual(select_best_model(tie_simple), 'transition')
        with self.assertRaises(ValueError):
            select_best_model({'lgbm': metrics['lgbm']})

    def test_exact_join_and_missing_filter(self):
        n = 4
        times = pd.date_range('2023-12-30 00:00', periods=n, freq='h')
        horizons = list(HORIZONS)
        l2_h = [3, 6, 10, 24]
        truth_all = np.full((n, len(horizons)), 3.0)
        truth_all[0, 0] = 4.0
        prob_l2 = np.stack([np.stack([_mass(n, h + i) for i in range(len(LGBM_MODELS))], axis=1) for h in range(len(l2_h))], axis=1)
        prob_nn = np.stack([np.stack([_mass(n, 10 + h + i) for i in range(len(NEURAL_MODELS))], axis=1) for h in range(len(horizons))], axis=1)
        prob_h1 = np.stack([np.stack([_mass(n, 20 + i) for i in range(len(LGBM_MODELS))], axis=1)], axis=1)
        # Row index 2: an unavailable Transformer row must be removed from the common set.
        prob_nn[2, 0, 0, :] = np.nan
        meta = {'schema': SCHEMA, 'smoke': False, 'horizons': horizons}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'lgbm_v2').mkdir()
            (root / 'h1').mkdir()
            lights = root / 'lgbm_v2' / 'val_predictions.npz'
            _write_cache(
                lights, times, l2_h, list(LGBM_MODELS),
                truth_all[:, [horizons.index(h) for h in l2_h]], prob_l2,
            )
            _write_cache(
                root / 'h1' / 'val_predictions.npz', times, [1], list(LGBM_MODELS),
                truth_all[:, [0]], prob_h1,
            )
            _write_cache(
                root / 'val_neural.npz', times, horizons, list(NEURAL_MODELS),
                truth_all, prob_nn, metadata=meta,
            )
            joined = load_split_data(root / 'lgbm_v2', root, root / 'h1', 'val')
            self.assertEqual(set(joined), set(HORIZONS))
            for h in HORIZONS:
                self.assertEqual(set(joined[h]['candidates']), set(MODELS))
                self.assertEqual(joined[h]['valid'], 3 if h == 1 else 4)
                self.assertTrue(np.isfinite(joined[h]['truth']).all())
                for p in joined[h]['candidates'].values():
                    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-6)
            # Corrupt truth on the neural cache; the exact join must refuse.
            bad = truth_all.copy()
            bad[0, horizons.index(3)] = 7.0
            _write_cache(
                root / 'val_neural.npz', times, horizons, list(NEURAL_MODELS),
                bad, prob_nn, metadata=meta,
            )
            with self.assertRaises(ValueError):
                load_split_data(root / 'lgbm_v2', root, root / 'h1', 'val')

    def test_operational_router_uses_only_selected_models(self):
        class FakeLGBM:
            def __init__(self):
                self.calls = 0

            def candidates(self, raw, ts):
                self.calls += 1
                h = '1' if self.kind == 'h1' else '3'
                model = 'lgbm' if self.kind == 'h1' else 'physics'
                mass = np.eye(28)[12 if self.kind == 'h1' else 9]
                return {h: {model: mass}}

        routes = {1: 'lgbm', 3: 'physics', 6: 'transformer', 10: 'transformer', 24: 'chronos'}
        policy = {
            'schema': SCHEMA,
            'candidate_models': list(MODELS),
            'horizons': {
                str(h): {
                    'model': m,
                    'target_lag_hours': h,
                    'chronos_temperature': 1.0,
                    'thresholds': {'5': 0.5, '7': 0.5},
                }
                for h, m in routes.items()
            },
        }
        obj = HorizonBestForecaster.__new__(HorizonBestForecaster)
        obj.policy = policy
        h1, v2 = FakeLGBM(), FakeLGBM()
        h1.kind, v2.kind = 'h1', 'v2'
        obj._get_lgbm_h1 = lambda: h1
        obj._get_lgbm_v2 = lambda: v2
        obj._get_transformer = lambda: object()
        raw = pd.DataFrame({'speed': np.ones(24)}, index=pd.date_range('2024-05-10 00:00', periods=24, freq='h'))
        tr = np.zeros((1, 2, 28))
        tr[0, 0, 12] = 1.0  # 6h -> 4.0
        tr[0, 1, 18] = 1.0  # 10h -> 6.0
        ch = np.zeros((1, 1, 28))
        ch[0, 0, 15] = 1.0  # 24h -> 5.0
        with patch('swxlib.horizon_best.transformer_many', return_value=tr) as tm, \
             patch('swxlib.horizon_best.chronos_many', return_value=ch) as cm:
            result = obj.predict('2024-05-10 18:00', raw)
        self.assertEqual(h1.calls, 1)
        self.assertEqual(v2.calls, 1)
        self.assertEqual(tm.call_args.kwargs['horizons'], (6, 10))
        self.assertEqual(cm.call_args.kwargs['horizons'], (24,))
        expected = {
            1: ('lgbm', 4.0, '2024-05-10T19:00:00+00:00', '2024-05-10T18:00:00+00:00', '2024-05-10T21:00:00+00:00'),
            3: ('physics', 3.0, '2024-05-10T21:00:00+00:00', '2024-05-10T21:00:00+00:00', '2024-05-11T00:00:00+00:00'),
            6: ('transformer', 4.0, '2024-05-11T00:00:00+00:00', '2024-05-11T00:00:00+00:00', '2024-05-11T03:00:00+00:00'),
            10: ('transformer', 6.0, '2024-05-11T04:00:00+00:00', '2024-05-11T03:00:00+00:00', '2024-05-11T06:00:00+00:00'),
            24: ('chronos', 5.0, '2024-05-11T18:00:00+00:00', '2024-05-11T18:00:00+00:00', '2024-05-11T21:00:00+00:00'),
        }
        for h, (model, kp, target, start, end) in expected.items():
            self.assertEqual(result[h]['model'], model)
            self.assertAlmostEqual(result[h]['kp'], kp)
            self.assertEqual(result[h]['target_lag_hours'], h)
            self.assertEqual(result[h]['target_time'], target)
            self.assertEqual(result[h]['kp_bin_start'], start)
            self.assertEqual(result[h]['kp_bin_end'], end)


if __name__ == '__main__':
    unittest.main()
