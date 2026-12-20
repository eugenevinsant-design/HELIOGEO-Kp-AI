"""Distributional, multi-horizon Kp and Dst StormTransformer."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=512):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        scale = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * scale)
        pe[:, 1::2] = torch.cos(position * scale)
        self.register_buffer('pe', pe.unsqueeze(0))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.shape[1]])


class TransformerEncoder(nn.Module):
    def __init__(self, config, n_features):
        super().__init__()
        self.input_projection = nn.Linear(n_features, config.d_model)
        self.pos_encoding = PositionalEncoding(config.d_model, config.dropout, max_len=config.context_length)
        layer = nn.TransformerEncoderLayer(d_model=config.d_model, nhead=config.nhead, dim_feedforward=config.dim_feedforward, dropout=config.dropout, activation=config.activation, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, config.num_encoder_layers, enable_nested_tensor=False)
        self.layer_norm = nn.LayerNorm(config.d_model)

    def forward(self, x):
        return self.layer_norm(self.encoder(self.pos_encoding(self.input_projection(x))))


class FocalLoss(nn.Module):
    """Binary focal loss: alpha is applied separately to each observation."""
    def __init__(self, gamma=2.0, alpha=0.75):
        super().__init__()
        self.gamma, self.alpha = gamma, alpha

    def forward(self, logits, targets):
        target = targets.to(logits.dtype)
        ce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
        pt = torch.exp(-ce)
        alpha_t = self.alpha * target + (1.0 - self.alpha) * (1.0 - target)
        return (alpha_t * (1.0 - pt).pow(self.gamma) * ce).mean()


def event_logits(logits, threshold_class):
    return torch.logsumexp(logits[..., threshold_class:], dim=-1) - torch.logsumexp(logits[..., :threshold_class], dim=-1)


class StormTransformer(nn.Module):
    def __init__(self, config, n_features):
        super().__init__()
        self.config = config
        self.encoder = TransformerEncoder(config, n_features)
        self.horizons = len(config.prediction_horizons)
        self.shared = nn.Sequential(nn.Linear(config.d_model * 2, config.d_model), nn.GELU(), nn.Dropout(config.dropout))
        self.kp_head = nn.Linear(config.d_model, self.horizons * 28)
        self.dst_head = nn.Linear(config.d_model, self.horizons)
        self.focal = FocalLoss(config.focal_gamma, config.focal_alpha)

    def forward(self, x):
        encoded = self.encoder(x)
        pooled = self.shared(torch.cat([encoded[:, -1], encoded.mean(dim=1)], dim=-1))
        return {'kp_logits': self.kp_head(pooled).reshape(-1, self.horizons, 28), 'dst_scaled': self.dst_head(pooled)}

    def compute_loss(self, output, batch):
        logits = output['kp_logits']
        truth = batch['kp_class'].long()
        nll = F.cross_entropy(logits.reshape(-1, 28), truth.reshape(-1))
        cdf = logits.softmax(dim=-1).cumsum(dim=-1)[..., :-1]
        thresholds = torch.arange(27, device=logits.device)
        expected_cdf = (truth.unsqueeze(-1) <= thresholds).to(logits.dtype)
        crps = (cdf - expected_cdf).square().mean()
        g1 = self.focal(event_logits(logits, 15), batch['is_storm'])
        g3 = self.focal(event_logits(logits, 21), batch['is_strong_storm'])
        focal = 0.5 * (g1 + g3)
        dst_loss = F.smooth_l1_loss(output['dst_scaled'], batch['dst_targets'] / self.config.dst_scale, reduction='none')
        mask = batch['dst_mask'].to(dst_loss.dtype)
        dst_loss = (dst_loss * mask).sum() / mask.sum().clamp_min(1.0)
        total = nll + self.config.loss_crps_weight * crps + self.config.loss_dst_weight * dst_loss + self.config.loss_focal_weight * focal
        return {'total': total, 'nll': nll, 'crps': crps, 'dst': dst_loss, 'focal': focal}


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
