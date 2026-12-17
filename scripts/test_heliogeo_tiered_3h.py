"""Contract tests for the tiered-tolerance 3-hour Kp model."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from swxlib.probability import normalize_mass
from swxlib.tiered_3h import (
    KP_GRID,
    SCHEMA,
    TIER_TOLS,
    TOL_EPS,
    TieredConfig,
    TieredTransformer,
    _tier_masks_np,
    align_component,
    align_components,
    evaluate_artifact,
    fit_ensemble,
    tier_eval,
    tier_loss_torch,
    tier_metrics,
    tier_objective,
    tier_point,
    tier_sample_weights,
    tier_tolerance,
)
from scripts.tiered_3h import _save_bundle, config_from_dict, probabilistic_summary


class TierMetricContracts(unittest.TestCase):
    def test_tier_boundaries(self):
        values = np.array([0.0, 3.0, 3.999, 4.0, 5.0, 5.999, 6.0, 7.0, 9.0])
        expected = np.array([1.0, 1.0, 1.0, 0.7, 0.7, 0.7, 0.5, 0.5, 0.5])
        np.testing.assert_allclose(tier_tolerance(values), expected)

    def test_tier_metrics_uses_truth_tolerance(self):
        truth = np.array([2.0, 2.0, 4.0, 4.0, 6.0, 6.0])
        pred = np.array([3.0, 3.3333333, 4.6666667, 4.6666667, 6.5, 5.5])
        # 2.0 +/-1.0 passes; 2.0 error 1.333 fails.
        # 4.0 +/-0.7 passes for 4.667 (0.667) and fails for 4.667? both pass.
        # 6.0 +/-0.5 passes for 6.5 and 5.5 exactly.
        m = tier_metrics(pred, truth)
        self.assertEqual(m['samples'], 6)
        self.assertAlmostEqual(m['tier_accuracy'], 5.0 / 6.0)

    def test_float32_boundary_still_counts_as_inside_tolerance(self):
        truth = np.array([np.float32(8.0 / 3.0), np.float32(4.0)], dtype=float)
        pred = np.array([5.0 / 3.0, 10.0 / 3.0])
        # First row is exactly one Kp unit below truth on the 1/3 grid, but
        # float32 storage makes the raw difference 1.00000008.
        m = tier_metrics(pred, truth)
        self.assertAlmostEqual(m['tier_accuracy'], 1.0)
        self.assertAlmostEqual(m['kp_accuracy_1_0'], 1.0)

    def test_tier_point_is_exact_bayes_rule(self):
        rng = np.random.default_rng(7)
        probs = rng.dirichlet(np.ones(28), size=25)
        got = tier_point(probs)
        tol_true = tier_tolerance(KP_GRID)
        for p, a in zip(probs, got):
            success = np.array([np.sum(p[np.abs(KP_GRID - c) <= tol_true + 1e-9]) for c in KP_GRID])
            best = success.max()
            chosen = success[int(round(a * 3))]
            self.assertAlmostEqual(chosen, best, places=12)

    def test_tier_point_uses_truth_tolerance_at_boundary(self):
        # Mass 1/3 on truth Kp=0 (quiet, +/-1.0) and 2/3 on truth Kp=4.0
        # (active, +/-0.7).  Candidate 10/3 succeeds on the Kp=4.0 mass only
        # (2/3).  Candidate 3.0 would succeed on both under a
        # *candidate*-tolerance rule, but fails for Kp=0 under the
        # truth-tolerance rule.  The exact rule must therefore return 10/3.
        p = np.zeros((1, 28))
        p[0, 0] = 1.0 / 3.0
        p[0, 12] = 2.0 / 3.0
        self.assertAlmostEqual(float(tier_point(p)[0]), KP_GRID[10])

    def test_storm_weights(self):
        y = np.array([0.0, 3.667, 4.0, 5.667, 6.0, 7.0, 9.0])
        w = tier_sample_weights(y)
        self.assertTrue(np.all(w[:2] == 1.0))
        self.assertTrue(np.all(w[2:4] == 1.8))
        self.assertTrue(np.allclose(w[4:6], [3.5, 5.0]))
        self.assertEqual(w[-1], 5.0)


class ObjectiveContracts(unittest.TestCase):
    def test_tier_eval_respects_raw_vs_probability_inputs(self):
        class FakeDataset:
            def get_label(self):
                return np.array([12, 18, 21], dtype=int)  # Kp 4, 6, 7

        raw = np.zeros((3, 28))
        raw[[0, 1, 2], [12, 18, 21]] = 10.0
        prob = np.exp(raw - raw.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
        self.assertEqual(tier_eval(raw, FakeDataset(), raw_scores=True),
                         tier_eval(prob, FakeDataset(), raw_scores=False))
        self.assertAlmostEqual(tier_eval(raw, FakeDataset(), raw_scores=True)[1], 1.0)

    def test_tier_loss_torch_zero_inside_and_penalty_outside(self):
        logits = torch.full((1, 28), -20.0)
        logits[0, 12] = 20.0  # Kp = 4.0, exactly inside the 4-6 tier
        logits.requires_grad_(True)
        # Perfect prediction: log mass is 0 and excess is 0.
        loss_ok = tier_loss_torch(logits, torch.tensor([4.0]), excess_weight=0.15)
        self.assertLess(float(loss_ok.detach()), 1e-3)
        # Mass concentrated outside the tolerance must be penalised.
        outside = torch.full((1, 28), -20.0)
        outside[0, 6] = 20.0  # Kp = 2.0, outside +/-0.7 around truth 4.0
        outside.requires_grad_(True)
        loss_bad = tier_loss_torch(outside, torch.tensor([4.0]), excess_weight=0.15)
        self.assertGreater(float(loss_bad.detach()), 10.0)

    def test_lgbm_custom_gradient_matches_finite_difference(self):
        class FakeDataset:
            def __init__(self, labels, weight):
                self.labels = labels
                self.weight = weight

            def get_label(self):
                return self.labels

            def get_weight(self):
                return self.weight

        labels = np.array([2, 12, 18, 24], dtype=int)  # Kp 0.67, 4, 6, 8
        weight = np.array([1.0, 1.8, 3.5, 5.0])
        rng = np.random.default_rng(11)
        preds = rng.normal(0.0, 0.7, size=(len(labels), 28))
        dataset = FakeDataset(labels, weight)
        grad, hess = tier_objective(preds, dataset)
        grad = grad.reshape(len(labels), 28)
        hess = hess.reshape(len(labels), 28)
        self.assertTrue(np.isfinite(grad).all())
        self.assertTrue(np.isfinite(hess).all())
        self.assertTrue((hess > 0).all())

        def loss_per_sample(z):
            p = np.exp(z - z.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            _, _, dist, inside, _ = _tier_masks_np(labels)
            under = (np.arange(28)[None, :] < labels[:, None]) & (labels[:, None] >= 15)
            mass = np.clip((p * inside).sum(axis=1), 1e-9, 1.0)
            excess = np.maximum(dist - tier_tolerance(labels / 3.0)[:, None], 0.0)
            excess = excess * np.where(under, 1.8, 1.0)
            expected = (p * excess).sum(axis=1)
            return weight * (-np.log(mass) + 0.15 * expected)

        eps = 1e-6
        numeric = np.zeros_like(preds)
        for i in range(len(labels)):
            for k in range(28):
                plus = preds.copy()
                minus = preds.copy()
                plus[i, k] += eps
                minus[i, k] -= eps
                numeric[i, k] = (loss_per_sample(plus)[i] - loss_per_sample(minus)[i]) / (2 * eps)
        np.testing.assert_allclose(grad, numeric, rtol=1e-4, atol=1e-5)


class LightGBMContracts(unittest.TestCase):
    def test_custom_tier_objective_trains_with_2d_gradients(self):
        try:
            import lightgbm as lgb
        except ImportError:
            self.skipTest('lightgbm is not installed')
        from swxlib.tiered_3h import predict_lgbm_probability

        rng = np.random.default_rng(3)
        n = 700
        x = rng.normal(size=(n, 4))
        y = np.clip((x[:, 0] * 2 + x[:, 1] * 1.5 + 4).astype(int), 0, 27)
        w = tier_sample_weights(y / 3.0)
        dataset = lgb.Dataset(x, label=y, weight=w, free_raw_data=False)
        params = {
            'objective': tier_objective, 'num_class': 28, 'metric': 'None',
            'num_leaves': 7, 'learning_rate': 0.05, 'min_data_in_leaf': 10,
            'verbosity': -1, 'num_threads': 1, 'seed': 1,
        }
        booster = lgb.train(params, dataset, num_boost_round=5)
        prob = predict_lgbm_probability(booster, x, 'tier')
        self.assertEqual(prob.shape, (n, 28))
        self.assertTrue(np.isfinite(prob).all())
        np.testing.assert_allclose(prob.sum(axis=1), 1.0, rtol=0, atol=1e-10)
        self.assertTrue((prob >= 0).all())


class TransformerContracts(unittest.TestCase):
    def test_forward_shapes_and_forecast_token_learning_signal(self):
        config = TieredConfig(
            d_model=16, nhead=2, num_encoder_layers=1, dim_feedforward=32,
            context_length=8, dropout=0.0, epochs=1, patience=1,
            transformer_seeds=(1,), lgbm_seeds=(1,),
            device='cpu', smoke=False,
        )
        model = TieredTransformer(config, n_features=5)
        context = torch.randn(3, config.context_length, 5)
        batch = {
            'kp_targets': torch.tensor([[1.0], [4.0], [6.0]]),
        }
        output = model(context)
        self.assertEqual(tuple(output['logits'].shape), (3, 28))
        self.assertEqual(tuple(output['point'].shape), (3,))
        self.assertEqual(tuple(output['event_logits'].shape), (3, 3))
        loss = model.compute_loss(output, batch)
        self.assertTrue(torch.isfinite(loss['total']))
        self.assertTrue(torch.isfinite(loss['wrong']))
        loss['total'].backward()
        self.assertIsNotNone(model.forecast_token.grad)
        self.assertGreater(float(model.forecast_token.grad.abs().sum()), 0.0)
        self.assertGreater(float(model.kp_head.weight.grad.abs().sum()), 0.0)

    def test_wrong_prediction_penalty_is_zero_inside_tolerance(self):
        config = TieredConfig(
            d_model=16, nhead=2, num_encoder_layers=1, dim_feedforward=32,
            context_length=8, dropout=0.0, epochs=1, patience=1,
            transformer_seeds=(1,), lgbm_seeds=(1,), device='cpu',
        )
        model = TieredTransformer(config, n_features=5)
        model.eval()
        context = torch.randn(2, config.context_length, 5)
        output = model(context)
        output['point'] = torch.tensor([3.2, 6.4])
        batch = {'kp_targets': torch.tensor([[3.0], [6.0]])}  # inside +-1.0 / +-0.5
        loss = model.compute_loss(output, batch)
        self.assertAlmostEqual(float(loss['wrong']), 0.0, places=7)
        # Outside tolerance the explicit mistake penalty is positive.
        output['point'] = torch.tensor([1.0, 5.0])
        loss_bad = model.compute_loss(output, batch)
        self.assertGreater(float(loss_bad['wrong'].detach()), 0.0)
        self.assertGreater(float(loss_bad['total'].detach()), float(loss['total'].detach()))


class ConfigAndArtifactContracts(unittest.TestCase):
    def test_config_validation_and_roundtrip(self):
        config = TieredConfig(lgbm_objectives=('weighted',), transformer_seeds=[1, 2])
        self.assertEqual(config.lgbm_objectives, ('weighted',))
        self.assertEqual(config.transformer_seeds, (1, 2))
        restored = config_from_dict(asdict(config))
        self.assertEqual(restored, config)
        with self.assertRaises(ValueError):
            TieredConfig(lgbm_objectives=())
        with self.assertRaises(ValueError):
            TieredConfig(lgbm_objectives=('bogus',))
        with self.assertRaises(ValueError):
            TieredConfig(transformer_seeds=())
        with self.assertRaises(ValueError):
            TieredConfig(d_model=15, nhead=4)
        with self.assertRaises(ValueError):
            TieredConfig(horizon=6)
        with self.assertRaises(ValueError):
            TieredConfig(years_train=[2014, 2023], years_val=[2023], years_test=[2024, 2025])
        with self.assertRaises(ValueError):
            TieredConfig(years_train=[2022], years_val=[2024], years_test=[2023])
        with self.assertRaises(ValueError):
            config_from_dict({'unknown_key': 1})

    def _synthetic_ensemble(self, seed=3, n=160):
        rng = np.random.default_rng(seed)
        times = np.datetime64('2023-01-01T00:00', 'ns') + np.arange(n).astype('timedelta64[h]')
        truth = rng.integers(0, 28, size=n) / 3.0
        cls = np.rint(truth * 3).astype(int)

        def noisy(noise):
            logits = rng.normal(0.0, noise, size=(n, 28))
            return normalize_mass(np.exp(logits - logits.max(axis=1, keepdims=True)))

        weighted = np.full((n, 28), 0.001)
        weighted[np.arange(n), cls] += 0.999
        weighted = normalize_mass(weighted)
        val = {'times': times, 'truth': truth, 'lgbm_tier': noisy(1.5),
               'lgbm_weighted': weighted, 'transformer': noisy(2.5)}
        test = {'times': times, 'truth': truth, 'lgbm_tier': noisy(1.7),
                'lgbm_weighted': normalize_mass(noisy(1.8)), 'transformer': noisy(2.2)}
        return val, test

    def test_fit_ensemble_is_validation_only_and_reconstructs_bag(self):
        config = TieredConfig(d_model=16, nhead=2, num_encoder_layers=1, dim_feedforward=32,
                              context_length=8, epochs=1, patience=1,
                              transformer_seeds=(1,), lgbm_seeds=(1,), device='cpu')
        val, test = self._synthetic_ensemble()
        first = fit_ensemble({'val': val, 'test': test}, config)
        self.assertAlmostEqual(sum(first['blend_weights'].values()), 1.0)
        self.assertAlmostEqual(first['weight_lgbm'] + first['weight_transformer'], 1.0)
        self.assertAlmostEqual(sum(first['lgbm_objective_weights'].values()), 1.0)
        self.assertGreater(first['lgbm_objective_weights']['lgbm_weighted'], 0.5)
        self.assertAlmostEqual(first['validation_selection']['tier_accuracy'], 1.0)
        rebuilt = normalize_mass(first['weight_lgbm'] * first['val_lgbm'] +
                                 first['weight_transformer'] * first['val_transformer'])
        np.testing.assert_allclose(rebuilt, first['val_probability'], rtol=0, atol=1e-12)
        # Corrupting every test probability and test truth must not alter any
        # validation-selected temperature, mix weight or validation PMF.
        changed_test = {
            'times': test['times'],
            'truth': np.zeros_like(test['truth']),
            'lgbm_tier': np.full_like(test['lgbm_tier'], 1.0 / 28.0),
            'lgbm_weighted': np.full_like(test['lgbm_weighted'], 1.0 / 28.0),
            'transformer': np.full_like(test['transformer'], 1.0 / 28.0),
        }
        second = fit_ensemble({'val': val, 'test': changed_test}, config)
        self.assertEqual(first['blend_weights'], second['blend_weights'])
        self.assertEqual(first['lgbm_objective_weights'], second['lgbm_objective_weights'])
        self.assertEqual(first['components'], second['components'])
        np.testing.assert_allclose(first['val_probability'], second['val_probability'])
        # Test predictions do change (they are produced by applying the frozen
        # fit), which confirms the second call really consumed changed test data.
        self.assertFalse(np.allclose(first['test_probability'], second['test_probability']))

    def test_align_components_three_way(self):
        times = np.array(['2023-01-01T00:00', '2023-01-01T01:00', '2023-01-01T02:00'],
                         dtype='datetime64[ns]')
        truth = np.array([1.0, 2.0, 3.0])
        p = np.full((3, 28), 1.0 / 28.0)

        def make(t, y, prob, n):
            return {'val_times': t[:n], 'val_truth': y[:n], 'val_probability': prob[:n],
                    'test_times': t[:n], 'test_truth': y[:n], 'test_probability': prob[:n]}

        bundles = {
            'lgbm_tier': make(times, truth, p, 3),
            'lgbm_weighted': make(times[:2], truth[:2], p[:2], 2),
            'transformer': make(times[1:], truth[1:], p[1:], 2),
        }
        aligned = align_components(bundles)
        np.testing.assert_array_equal(
            aligned['val']['times'],
            np.array(['2023-01-01T01:00'], dtype='datetime64[ns]'))
        np.testing.assert_allclose(aligned['val']['truth'], [2.0])
        for name in bundles:
            self.assertEqual(aligned['val'][name].shape, (1, 28))
        bundles['transformer']['val_truth'] = np.array([9.0, 3.0])
        with self.assertRaises(ValueError):
            align_components(bundles)

    def test_probabilistic_summary_matches_tier_point_and_crps(self):
        rng = np.random.default_rng(5)
        p = rng.dirichlet(np.ones(28), size=40)
        y = rng.integers(0, 28, size=40) / 3.0
        summary = probabilistic_summary(p, y)
        direct = tier_metrics(tier_point(p), y)
        self.assertAlmostEqual(summary['tier_accuracy'], direct['tier_accuracy'])
        self.assertTrue(np.isfinite(summary['crps']))
        self.assertTrue(np.isfinite(summary['nll']))

    def test_align_component_requires_matching_truth(self):
        times = np.array(['2023-01-01T00:00', '2023-01-01T01:00'], dtype='datetime64[ns]')
        p = np.full((2, 28), 1.0 / 28.0)
        y = np.array([1.0, 2.0])
        a = {'val_times': times, 'val_truth': y, 'val_probability': p,
             'test_times': times[:1], 'test_truth': y[:1], 'test_probability': p[:1]}
        b = {k: (v.copy() if hasattr(v, 'copy') else v) for k, v in a.items()}
        b['val_truth'] = y + 0.5
        with self.assertRaises(ValueError):
            align_component(a, b)

    def test_evaluate_artifact_checks_schema_alignment_and_saves_metrics(self):
        config = TieredConfig(d_model=16, nhead=2, num_encoder_layers=1, dim_feedforward=32,
                              context_length=8, epochs=1, patience=1,
                              transformer_seeds=(1,), lgbm_seeds=(1,), device='cpu')
        times = np.array(['2023-01-01T00:00', '2023-01-01T03:00'], dtype='datetime64[ns]')
        truth = np.array([1.0, 4.0])
        p = np.full((2, 28), 1.0 / 28.0)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'config.json').write_text(json.dumps(asdict(config)), encoding='utf-8')
            _save_bundle(root / 'lgbm_predictions.npz', {
                'val_times': times, 'val_truth': truth, 'val_probability': p,
                'test_times': times, 'test_truth': truth, 'test_probability': p,
            })
            _save_bundle(root / 'transformer_predictions.npz', {
                'val_times': times, 'val_truth': truth, 'val_probability': p,
                'test_times': times, 'test_truth': truth, 'test_probability': p,
            })
            _save_bundle(root / 'ensemble_predictions.npz', {
                'val_times': times, 'val_truth': truth, 'val_probability': p,
                'test_times': times, 'test_truth': truth, 'test_probability': p,
            })
            metrics = evaluate_artifact(root, save=True)
            self.assertTrue((root / 'metrics.json').exists())
            self.assertEqual(metrics['splits']['val']['samples'], 2)
            self.assertEqual(set(metrics['splits']['val']['models']),
                             {'lgbm_bag', 'transformer_bag', 'tiered_ensemble'})
            self.assertIn('crps', metrics['splits']['val']['models']['tiered_ensemble'])
            # Corrupting one component's time alignment must fail closed.
            _save_bundle(root / 'transformer_predictions.npz', {
                'val_times': times[::-1], 'val_truth': truth, 'val_probability': p,
                'test_times': times, 'test_truth': truth, 'test_probability': p,
            })
            with self.assertRaises(ValueError):
                evaluate_artifact(root, save=False)
            # Unsupported schema must also fail.
            np.savez_compressed(root / 'ensemble_predictions.npz',
                                schema=np.asarray('wrong_schema'),
                                horizon=np.asarray(3))
            with self.assertRaises(ValueError):
                evaluate_artifact(root, save=False)


if __name__ == '__main__':
    unittest.main(verbosity=2)
