"""SWX Transformer — Kp-прогноз на трансформерах.

Двухуровневая архитектура:
  1. Classifier: P(Kp≥5), P(Kp≥7) — binary cross-entropy
  2. Regressor: Kp value — MSE (conditional on storm probability)

Временной контекст: 48h окно → 1, 3, 6, 24h прогнозы
"""
from .config import Config
from .features import StormFeatures
from .data import StormDataset
from .models import StormTransformer

__all__ = ["Config", "StormFeatures", "StormDataset", "StormTransformer"]
