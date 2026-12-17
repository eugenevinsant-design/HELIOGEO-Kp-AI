"""Strict checkpoint-bound probabilistic inference on raw hourly data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from swxlib.dataset import hourly_grid, load_hourly_frame
from swxlib.probability import summarize_mass
from .config import Config, SCHEMA
from .features import StormFeatures
from .data import FeatureScaler, context_quality
from .models import StormTransformer
from .train import probabilities, resolve_device


class StormPredictor:
    def __init__(self, config=None, model_path=None, *, allow_smoke=False):
        requested = config or Config()
        path = Path(model_path or Path(requested.output_dir) / 'best_model.pt')
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state.get('schema') != SCHEMA:
            raise ValueError('Legacy checkpoint is incompatible; train StormTransformer v2')
        if state.get('smoke') and not allow_smoke:
            raise ValueError('Smoke checkpoint is not a deployable forecast model')
        self.config = Config(**state['config'])
        self.device = resolve_device(requested.device)
        self.features = StormFeatures(self.config)
        self.scaler = FeatureScaler.from_state_dict(state['scaler'])
        if state['n_features'] != 2 * len(self.scaler.columns):
            raise ValueError('Checkpoint feature manifest mismatch')
        self.model = StormTransformer(self.config, state['n_features'])
        self.model.load_state_dict(state['model_state'], strict=True)
        self.model.to(self.device).eval()
        self.temperatures, self.thresholds = state['temperatures'], state['thresholds']
        self.smoke = bool(state.get('smoke'))

    @torch.inference_mode()
    def forecast(self, df, when=None):
        raw = hourly_grid(df)
        issue = pd.Timestamp(when) if when is not None else raw.index[-1] + pd.Timedelta(hours=1)
        if issue.tzinfo is not None:
            issue = issue.tz_convert('UTC').tz_localize(None)
        if issue != issue.floor('h') or issue > raw.index[-1] + pd.Timedelta(hours=1) or issue < raw.index[0]:
            raise ValueError('Issue must be an available UTC hour, at most one hour after the newest observation')
        raw = raw.loc[:issue].reindex(pd.date_range(raw.index[0], issue, freq='h', name='time'))
        feat = self.features.compute(raw)
        coverage, age = context_quality(feat, self.config)
        if len(feat) < self.config.context_length or not np.isfinite(coverage[-1]) or coverage[-1] < self.config.min_wind_coverage or not np.isfinite(age[-1]) or age[-1] > self.config.max_wind_age_hours:
            raise ValueError('Insufficient recent solar-wind context; no forecast produced')
        x = self.scaler.transform(feat.iloc[-self.config.context_length:])
        output = self.model(torch.from_numpy(x).unsqueeze(0).to(self.device))
        prob = probabilities(output['kp_logits'].cpu().numpy(), self.temperatures)[0]
        dst = output['dst_scaled'].cpu().numpy()[0] * self.config.dst_scale
        if not np.isfinite(dst).all():
            raise FloatingPointError('Invalid Dst forecast')
        result = {}
        for i, h in enumerate(self.config.prediction_horizons):
            thresholds={level:self.thresholds[level][i] for level in ('5','7')}
            result[str(h)]={**summarize_mass(prob[i],thresholds=thresholds),'dst_nt':float(dst[i]),'target_time':(issue+pd.Timedelta(hours=h)).isoformat()+'+00:00','probability_status':'validation_temperature_scaled_not_operationally_validated'}
        return {'when': issue.isoformat() + '+00:00', 'model': SCHEMA, 'horizons': result, 'quality': {'wind_coverage': float(coverage[-1]), 'wind_age_hours': float(age[-1]), 'archive_revision_aware': False, 'assumed_kp_delay_hours': self.config.kp_publication_delay_hours, 'smoke': self.smoke}}

    def predict(self, df, horizon=3, *, when=None):
        result = self.forecast(df, when=when)
        if str(horizon) not in result['horizons']:
            raise ValueError('Horizon not trained in this checkpoint')
        return {**result['horizons'][str(horizon)], 'horizon': horizon, 'when': result['when']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default=None)
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--when', default=None)
    parser.add_argument('--years', type=int, nargs='+', default=[2024, 2025])
    parser.add_argument('--json', default=None)
    parser.add_argument('--allow-smoke', action='store_true')
    args = parser.parse_args()
    predictor = StormPredictor(Config(device=args.device), args.model, allow_smoke=args.allow_smoke)
    raw = load_hourly_frame(args.years, data_dir=args.data_dir, strict=True)
    result = predictor.forecast(raw, when=args.when)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.json:
        Path(args.json).write_text(text, encoding='utf-8')
    else:
        print(text)


if __name__ == '__main__':
    main()
