"""Compact causal windows, train-only scaling and purged time splits."""
from __future__ import annotations

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from swxlib.dataset import hourly_grid, load_hourly_frame
from .features import StormFeatures


class FeatureScaler:
    def __init__(self, columns, center, scale):
        self.columns = list(columns)
        self.center = np.asarray(center, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        if len(set(self.columns)) != len(self.columns) or self.center.shape != (len(self.columns),) or self.scale.shape != self.center.shape or not np.isfinite(self.center).all() or not np.isfinite(self.scale).all() or (self.scale <= 0).any():
            raise ValueError('Invalid scaler manifest')

    @classmethod
    def fit(cls, frame):
        columns, centers, scales = [], [], []
        for col in frame.columns:
            values = frame[col].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if not len(values):
                continue
            columns.append(col)
            centers.append(float(values.mean()))
            std = float(values.std())
            scales.append(std if std > 1e-8 else 1.0)
        if not columns or not {'speed', 'bz_gsm'}.issubset(columns):
            raise ValueError('Training data lack usable solar-wind channels')
        return cls(columns, centers, scales)

    def transform(self, frame):
        values = frame.reindex(columns=self.columns).to_numpy(dtype=float)
        missing = ~np.isfinite(values)
        scaled = (values - self.center) / self.scale
        scaled[missing] = 0.0
        scaled = np.clip(scaled, -20.0, 20.0)
        return np.ascontiguousarray(np.concatenate([scaled, missing.astype(float)], axis=1), dtype=np.float32)

    def state_dict(self):
        return {'columns': self.columns, 'center': self.center.tolist(), 'scale': self.scale.tolist()}

    @classmethod
    def from_state_dict(cls, state):
        return cls(state['columns'], state['center'], state['scale'])


def split_bounds(config):
    groups = [sorted(config.years_train), sorted(config.years_val), sorted(config.years_test)]
    for years in groups:
        if not years or years != list(range(years[0], years[-1] + 1)):
            raise ValueError('Each split must contain contiguous distinct years')
    if groups[0][-1] >= groups[1][0] or groups[1][-1] >= groups[2][0]:
        raise ValueError('Train, validation and test must be ordered and disjoint')
    return {name: (pd.Timestamp(f'{ys[0]}-01-01'), pd.Timestamp(f'{ys[-1]+1}-01-01')) for name, ys in zip(('train', 'val', 'test'), groups)}


def context_quality(features, config):
    good = features[['speed', 'bz_gsm']].notna().all(axis=1)
    coverage = good.astype(float).rolling(config.context_length, min_periods=config.context_length).mean()
    position = np.arange(len(good), dtype=float)
    last_good = pd.Series(np.where(good.to_numpy(), position, np.nan), index=features.index).ffill()
    age = position - last_good.to_numpy() + config.observation_lag_hours
    return coverage.to_numpy(), age


class StormDataset(Dataset):
    def __init__(self, raw, features, values, scaler, config, split, bounds):
        self.config = config
        self.split = split
        self.scaler = scaler
        self.values = values
        self.index = raw.index
        self.feature_columns = scaler.columns
        kp = raw['kp'].where(raw['kp'].between(0.0, 9.0))
        dst = raw.get('dst', pd.Series(np.nan, index=raw.index))
        horizons = config.prediction_horizons
        self.kp_targets = np.column_stack([kp.shift(-h).to_numpy(dtype=float) for h in horizons])
        self.dst_targets = np.column_stack([dst.shift(-h).to_numpy(dtype=float) for h in horizons])
        coverage, age = context_quality(features, config)
        start, end = bounds
        target_end = (raw.index + pd.Timedelta(hours=max(horizons))).floor('3h') + pd.Timedelta(hours=3)
        eligible = (raw.index >= start) & (raw.index < end) & (target_end <= end)
        eligible &= np.isfinite(self.kp_targets).all(axis=1)
        eligible &= np.arange(len(raw)) >= config.context_length - 1
        eligible &= (coverage >= config.min_wind_coverage) & (age <= config.max_wind_age_hours)
        self.issue_positions = np.flatnonzero(eligible)
        if config.smoke and len(self.issue_positions):
            limit = 256 if split == 'train' else 128
            positions = np.linspace(0, len(self.issue_positions) - 1, min(limit, len(self.issue_positions)), dtype=int)
            self.issue_positions = self.issue_positions[positions]
        if not len(self.issue_positions):
            raise ValueError(f'No eligible {split} windows')

    @property
    def n_features(self):
        return self.values.shape[1]

    def __len__(self):
        return len(self.issue_positions)

    def __getitem__(self, idx):
        pos = int(self.issue_positions[idx])
        start = pos - self.config.context_length + 1
        kp = self.kp_targets[pos].astype(np.float32)
        dst = self.dst_targets[pos]
        dst_mask = np.isfinite(dst)
        return {'context': self.values[start:pos + 1], 'kp_targets': kp, 'kp_class': np.rint(kp * 3).astype(np.int64), 'dst_targets': np.where(dst_mask, dst, 0.0).astype(np.float32), 'dst_mask': dst_mask, 'is_storm': (kp >= 5).astype(np.float32), 'is_strong_storm': (kp >= 7).astype(np.float32)}


def load_and_prepare_data(config, raw=None):
    bounds = split_bounds(config)
    if raw is None:
        years = config.years_train + config.years_val + config.years_test
        raw = load_hourly_frame(years, data_dir=config.data_dir, strict=True)
    raw = hourly_grid(raw)
    if 'kp' not in raw:
        raise ValueError('Missing Kp verification truth')
    features = StormFeatures(config).compute(raw)
    start, end = bounds['train']
    train_features = features.loc[(features.index >= start) & (features.index < end)]
    if train_features.empty:
        raise ValueError('Missing training interval')
    scaler = FeatureScaler.fit(train_features)
    values = scaler.transform(features)
    datasets = tuple(StormDataset(raw, features, values, scaler, config, name, bounds[name]) for name in ('train', 'val', 'test'))
    print('Eligible windows:', {ds.split: len(ds) for ds in datasets}, '| input channels:', values.shape[1], flush=True)
    return datasets
