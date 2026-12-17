"""Synthetic independent tests for StormTransformer v2 contracts."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from swx_transformer.config import Config, SCHEMA
from swx_transformer.features import StormFeatures
from swx_transformer.data import load_and_prepare_data, FeatureScaler
from swx_transformer.models import StormTransformer, FocalLoss
from swx_transformer.train import probabilities, fit_decisions, fit_temperatures, Trainer
from swx_transformer.predict import StormPredictor


def cfg():
    return Config(years_train=[2020], years_val=[2021], years_test=[2022], context_length=12, d_model=16, nhead=4, num_encoder_layers=1, dim_feedforward=32, dropout=0.0, device='cpu', epochs=1, batch_size=8, smoke=True)


def raw_frame():
    blocks = []
    for j, year in enumerate((2020, 2021, 2022)):
        idx = pd.date_range(f'{year}-01-01', periods=180, freq='h')
        t = np.arange(len(idx))
        blocks.append(pd.DataFrame({'speed': 400.0 + 100*j + t/10, 'density': 5.0 + t/100, 'bt': 8.0, 'by_gsm': 2.0, 'by_gse': 100.0, 'bz_gsm': -5.0, 'dst': -20.0-t/10, 'kp': ((t//3) % 28)/3}, index=idx))
    return pd.concat(blocks)


class Contracts(unittest.TestCase):
    def test_future_and_gsm(self):
        config = cfg()
        raw = raw_frame().iloc[:180]
        issue = raw.index[60]
        before = StormFeatures(config).compute(raw)
        changed = raw.copy()
        changed.loc[issue:, ['speed', 'bz_gsm', 'kp', 'dst']] = 999.0
        changed['by_gse'] = -999.0
        after = StormFeatures(config).compute(changed)
        pd.testing.assert_frame_equal(before.loc[:issue], after.loc[:issue])
        self.assertAlmostEqual(before.loc[issue, 'speed'], raw.loc[issue-pd.Timedelta(hours=1), 'speed'])
        self.assertGreater(before.loc[issue, 'newell_log'], 0)

    def test_purge_targets_and_scaler(self):
        config = cfg()
        raw = raw_frame()
        train, val, test = load_and_prepare_data(config, raw)
        sample = val[0]
        issue = val.index[val.issue_positions[0]]
        np.testing.assert_allclose(sample['kp_targets'], [raw.loc[issue+pd.Timedelta(hours=h), 'kp'] for h in config.prediction_horizons])
        self.assertEqual(sample['context'].shape, (config.context_length, train.n_features))
        self.assertTrue(np.isfinite(sample['context']).all())
        changed = raw.copy()
        changed.loc[changed.index.year >= 2021, 'speed'] += 1000
        train2, _, _ = load_and_prepare_data(config, changed)
        self.assertEqual(train.scaler.state_dict(), train2.scaler.state_dict())
        for ds, boundary in [(train, '2021-01-01'), (val, '2022-01-01'), (test, '2023-01-01')]:
            last = ds.index[ds.issue_positions[-1]]
            self.assertLessEqual((last + pd.Timedelta(hours=24)).floor('3h') + pd.Timedelta(hours=3), pd.Timestamp(boundary))

    def test_missing_masks(self):
        data = pd.DataFrame({'speed': [400., 450., np.nan], 'bz_gsm': [-2., -4., -3.]})
        scaler = FeatureScaler.fit(data)
        z = scaler.transform(data)
        self.assertEqual(z[2, 0], 0)
        self.assertEqual(z[2, 2], 1)
        self.assertEqual(z[0, 2], 0)
        self.assertTrue(np.isfinite(z).all())

    def test_focal_alpha_applied(self):
        logits = torch.zeros(1)
        pos = FocalLoss(gamma=0, alpha=0.75)(logits, torch.ones(1))
        neg = FocalLoss(gamma=0, alpha=0.75)(logits, torch.zeros(1))
        self.assertAlmostEqual(float(pos/neg), 3.0, places=5)

    def test_distribution_and_loss(self):
        config = cfg()
        train, _, _ = load_and_prepare_data(config, raw_frame())
        batch = next(iter(DataLoader(train, batch_size=4)))
        model = StormTransformer(config, train.n_features)
        output = model(batch['context'])
        loss = model.compute_loss(output, batch)['total']
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        prob = probabilities(output['kp_logits'].detach().numpy(), [1.] * len(config.prediction_horizons))
        self.assertEqual(prob.shape, (4, 5, 28))
        np.testing.assert_allclose(prob.sum(axis=-1), 1.)
        self.assertTrue((prob[..., 21:].sum(-1) <= prob[..., 15:].sum(-1)).all())

    def test_validation_fit_and_frozen_test(self):
        config = cfg()
        train, val, test = load_and_prepare_data(config, raw_frame())
        model = StormTransformer(config, train.n_features)
        trainer = Trainer(config, model, train, val)
        trainer.temperatures = [1.] * 5
        trainer.thresholds = {'5': [0.3]*5, '7': [0.4]*5}
        fake = {'logits': np.zeros((4, 5, 28)), 'kp': np.full((4, 5), 6.), 'dst': np.zeros((4, 5)), 'dst_pred': np.zeros((4, 5)), 'dst_mask': np.ones((4, 5), dtype=bool)}
        with patch.object(trainer, 'validate', return_value=fake), patch('swx_transformer.train.fit_temperatures', side_effect=AssertionError('Test calibration forbidden')), patch('swx_transformer.train.fit_decisions', side_effect=AssertionError('Test threshold tuning forbidden')):
            metrics = trainer.test(test)
        self.assertEqual(metrics['10']['g1']['threshold'], 0.3)
        self.assertEqual(metrics['10']['g3']['threshold'], 0.4)
        self.assertIsNone(fit_decisions(np.zeros((10,5)), np.full((10,5,28), 1/28))['7'][0])

    def test_checkpoint_roundtrip(self):
        config = cfg()
        train, val, _ = load_and_prepare_data(config, raw_frame())
        trainer = Trainer(config, StormTransformer(config, train.n_features), train, val)
        with tempfile.TemporaryDirectory() as tmp:
            trainer.output_dir = Path(tmp)
            trainer.best_state = trainer.model.state_dict()
            trainer.temperatures = [1.] * 5
            trainer.thresholds = {'5': [None]*5, '7': [None]*5}
            trainer.save_checkpoint()
            path = Path(tmp)/'best_model.pt'
            with self.assertRaises(ValueError):
                StormPredictor(config, path)
            predictor = StormPredictor(config, path, allow_smoke=True)
            raw = raw_frame().iloc[:180]
            issue = raw.index[100]
            a = predictor.forecast(raw, when=issue)
            b = predictor.forecast(raw.loc[:issue], when=issue)
            self.assertEqual(a, b)
            self.assertEqual(a['model'], SCHEMA)
            for value in a['horizons'].values():
                self.assertLessEqual(value['p_strong'], value['p_storm'])
                self.assertAlmostEqual(value['p_quiet']+value['p_active']+value['p_storm'], 1.0)
                self.assertIsNone(value['alert_g3'])


if __name__ == '__main__':
    unittest.main()
