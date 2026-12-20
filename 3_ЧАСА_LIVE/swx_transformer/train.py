"""Chronological training, validation-only calibration and frozen test metrics."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score, f1_score

from .config import SCHEMA
from .models import count_parameters
from swxlib.point_decision import optimal_point

KP_VALUES = np.arange(28, dtype=float) / 3.0


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name):
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if str(name).startswith('cuda') and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def probabilities(logits, temperatures):
    logits = np.asarray(logits, dtype=np.float64)
    temperatures = np.asarray(temperatures, dtype=float)
    if logits.ndim != 3 or logits.shape[-1] != 28 or temperatures.shape != (logits.shape[1],) or not np.isfinite(logits).all() or not np.isfinite(temperatures).all() or (temperatures <= 0).any():
        raise ValueError('Invalid probability inputs')
    z = logits / temperatures[None, :, None]
    z -= z.max(axis=-1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=-1, keepdims=True)


def fit_temperatures(logits, targets):
    """Fit one temperature per horizon by held-out categorical log loss."""
    classes = np.rint(targets * 3).astype(int)
    result = []
    grid = np.unique(np.r_[1.0, np.geomspace(0.5, 4.0, 41)])
    for h in range(logits.shape[1]):
        if len(classes) < 100:
            result.append(1.0)
            continue
        best = (float('inf'), 1.0)
        for temperature in grid:
            p = probabilities(logits[:, h:h+1], [temperature])[:, 0]
            loss = float(-np.log(np.clip(p[np.arange(len(p)), classes[:, h]], 1e-15, 1.0)).mean())
            if loss < best[0]:
                best = (loss, float(temperature))
        result.append(best[1])
    return result


def fit_threshold(y, p):
    y = np.asarray(y, dtype=bool)
    if y.sum() < 5 or (~y).sum() < 5:
        return None
    best = (-1.0, 0.5)
    for threshold in np.linspace(0.01, 0.99, 99):
        f1 = float(f1_score(y, p >= threshold, zero_division=0))
        best = max(best, (f1, float(threshold)))
    return best[1] if best[0] > 0 else None


def fit_decisions(targets, prob):
    return {str(level): [fit_threshold(targets[:, i] >= level, prob[:, i, level * 3:].sum(axis=-1)) for i in range(prob.shape[1])] for level in (5, 7)}


def binary_metrics(y, p, threshold):
    y = np.asarray(y, dtype=bool)
    out = {'positives': int(y.sum()), 'negatives': int((~y).sum()), 'brier': float(np.mean((p - y) ** 2)), 'average_precision': float(average_precision_score(y, p)) if y.any() and (~y).any() else None, 'threshold': threshold}
    if threshold is None:
        return out
    pred = p >= threshold
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    tn = int((~pred & ~y).sum())
    recall = tp / (tp + fn) if tp + fn else None
    fpr = fp / (fp + tn) if fp + tn else None
    out.update(tp=tp, fp=fp, fn=fn, tn=tn, precision=tp / (tp + fp) if tp + fp else None, recall=recall, false_alarm_ratio=fp / (tp + fp) if tp + fp else None, f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None, tss=recall-fpr if recall is not None and fpr is not None else None)
    return out


def forecast_metrics(result, horizons, temperatures, thresholds):
    prob = probabilities(result['logits'], temperatures)
    truth = result['kp']
    points = optimal_point(prob)[0]
    errors = np.abs(points - truth)
    med = (prob.cumsum(axis=-1) < 0.5).sum(axis=-1) / 3.0
    med_errors = np.abs(med - truth)
    metrics = {}
    for i, h in enumerate(horizons):
        valid_dst = result['dst_mask'][:, i].astype(bool)
        dst_error = np.abs(result['dst_pred'][:, i] - result['dst'][:, i])
        target_class = np.rint(truth[:, i] * 3).astype(int)
        actual_cdf = target_class[:, None] <= np.arange(27)
        cdf = prob[:, i].cumsum(axis=-1)[:, :-1]
        metrics[str(h)] = {'samples': len(truth), 'kp_mae': float(errors[:, i].mean()), 'kp_accuracy_0_5': float((errors[:, i] <= 0.5 + 1e-6).mean()), 'kp_accuracy_1_5': float((errors[:, i] <= 1.5 + 1e-6).mean()), 'kp_median_mae': float(med_errors[:, i].mean()), 'kp_median_accuracy_0_5': float((med_errors[:, i] <= 0.5 + 1e-6).mean()), 'point_rule': 'maximize_probability_within_0_5_on_kp_grid', 'kp_crps': float(np.sum((cdf - actual_cdf) ** 2, axis=-1).mean() / 3.0), 'dst_mae_nt': float(dst_error[valid_dst].mean()) if valid_dst.any() else None, 'dst_samples': int(valid_dst.sum()), 'g1': binary_metrics(truth[:, i] >= 5, prob[:, i, 15:].sum(axis=-1), thresholds['5'][i]), 'g3': binary_metrics(truth[:, i] >= 7, prob[:, i, 21:].sum(axis=-1), thresholds['7'][i])}
    return metrics


class Trainer:
    def __init__(self, config, model, train_dataset, val_dataset, n_features=None):
        self.config = config
        self.device = resolve_device(config.device)
        self.model = model.to(self.device)
        self.train_dataset, self.val_dataset = train_dataset, val_dataset
        self.n_features = train_dataset.n_features
        if n_features is not None and n_features != self.n_features:
            raise ValueError('Model feature dimension mismatch')
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=config.epochs)
        self.best_state = None
        self.temperatures = None
        self.thresholds = None
        self.output_dir = Path(config.output_dir)
        print(f'Device: {self.device}; parameters: {count_parameters(model):,}', flush=True)

    def _loader(self, dataset, shuffle=False):
        generator = torch.Generator().manual_seed(self.config.seed)
        return DataLoader(dataset, batch_size=self.config.batch_size, shuffle=shuffle, num_workers=self.config.num_workers, generator=generator, pin_memory=self.device.type == 'cuda')

    def train_epoch(self, loader):
        self.model.train()
        total, count = 0.0, 0
        for batch in loader:
            batch = {key: value.to(self.device) for key, value in batch.items()}
            self.optimizer.zero_grad(set_to_none=True)
            loss = self.model.compute_loss(self.model(batch['context']), batch)['total']
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm, error_if_nonfinite=True)
            self.optimizer.step()
            n = len(batch['context'])
            total += float(loss.detach()) * n
            count += n
        return total / count

    @torch.no_grad()
    def validate(self, loader):
        self.model.eval()
        result = {k: [] for k in ('logits', 'kp', 'dst', 'dst_pred', 'dst_mask')}
        total, count = 0.0, 0
        for batch in loader:
            batch = {key: value.to(self.device) for key, value in batch.items()}
            output = self.model(batch['context'])
            loss = self.model.compute_loss(output, batch)['total']
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite evaluation loss')
            n = len(batch['context'])
            total += float(loss) * n
            count += n
            for name, tensor in [('logits', output['kp_logits']), ('kp', batch['kp_targets']), ('dst', batch['dst_targets']), ('dst_pred', output['dst_scaled'] * self.config.dst_scale), ('dst_mask', batch['dst_mask'])]:
                result[name].append(tensor.detach().cpu().numpy())
        return {**{k: np.concatenate(v) for k, v in result.items()}, 'loss': total / count}

    def train(self):
        train_loader = self._loader(self.train_dataset, shuffle=True)
        val_loader = self._loader(self.val_dataset)
        history, best_loss, stale = [], float('inf'), 0
        for epoch in range(1, self.config.epochs + 1):
            train_loss = self.train_epoch(train_loader)
            val = self.validate(val_loader)
            val_loss = val['loss']
            history.append({'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss})
            print(f'Epoch {epoch}/{self.config.epochs}: train={train_loss:.5f} val={val_loss:.5f}', flush=True)
            self.scheduler.step()
            if val_loss < best_loss:
                best_loss, stale = val_loss, 0
                self.best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                stale += 1
                if stale >= self.config.patience:
                    break
        self.model.load_state_dict(self.best_state)
        val = self.validate(val_loader)
        self.temperatures = fit_temperatures(val['logits'], val['kp'])
        self.thresholds = fit_decisions(val['kp'], probabilities(val['logits'], self.temperatures))
        self.val_metrics = forecast_metrics(val, self.config.prediction_horizons, self.temperatures, self.thresholds)
        self.save_checkpoint()
        return history

    def save_checkpoint(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        payload = {'schema': SCHEMA, 'config': asdict(self.config), 'n_features': self.n_features, 'scaler': self.train_dataset.scaler.state_dict(), 'model_state': self.best_state, 'temperatures': self.temperatures, 'thresholds': self.thresholds, 'archive_revision_aware': False, 'smoke': bool(self.config.smoke)}
        dest = self.output_dir / 'best_model.pt'
        tmp = dest.with_suffix('.tmp')
        torch.save(payload, tmp)
        tmp.replace(dest)
        print(f'Checkpoint: {dest}', flush=True)

    def test(self, test_dataset):
        if self.temperatures is None or self.thresholds is None:
            raise RuntimeError('Train and calibrate on validation before testing')
        # Never fit temperatures or thresholds against test observations.
        result = self.validate(self._loader(test_dataset))
        return forecast_metrics(result, self.config.prediction_horizons, self.temperatures, self.thresholds)

    def save_report(self, history, test_metrics):
        report = {'schema': SCHEMA, 'config': asdict(self.config), 'history': history, 'validation': self.val_metrics, 'test': test_metrics, 'temperatures': self.temperatures, 'thresholds': self.thresholds, 'threshold_selection': 'validation_f1_only', 'archive_revision_aware': False, 'smoke': bool(self.config.smoke)}
        dest = self.output_dir / 'training_history.json'
        tmp = dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        tmp.replace(dest)
        print(f'Report: {dest}', flush=True)
