"""Chronos-Bolt zero-shot прогноз Kp на горизонтах 3/6/10/24 ч.

Берём ряд Kp (часовой), для каждой точки теста подаём контекст прошлых
значений (без будущего), просим прогноз на 24 шага, извлекаем нужные
горизонты и считаем метрику ±1.5 Kp + MAE/RMSE.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from chronos import ChronosBoltPipeline

from swxlib.dataset import build_kp_dataset

HORIZONS = (3, 6, 10, 24)
TOLERANCE = 1.5
CONTEXT = 512          # часов истории на вход
MAX_STEPS = 24         # максимум горизонта
TEST_STRIDE = 6        # шаг по тесту (каждые 6 часов) для скорости
MODEL = "amazon/chronos-bolt-base"


def snap(kp: np.ndarray) -> np.ndarray:
    return np.clip(np.round(kp * 3) / 3, 0.0, 9.0)


def main() -> None:
    df = build_kp_dataset(range(2014, 2026), horizons=(24,), lags=None)
    kp = df["kp"].to_numpy(dtype=np.float32)
    idx = df.index
    year = idx.year

    # Тестовые индексы: >= 2024, с достаточным контекстом и будущим.
    test_positions = np.where((year >= 2024))[0]
    test_positions = test_positions[test_positions >= CONTEXT]
    test_positions = test_positions[test_positions <= len(kp) - MAX_STEPS - 1]
    test_positions = test_positions[::TEST_STRIDE]
    print(f"test points: {len(test_positions)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    pipe = ChronosBoltPipeline.from_pretrained(MODEL, device_map=device, torch_dtype=torch.float32)

    # Батчами: контекст -> прогноз 24 шага
    batch_size = 64
    preds = {}  # h -> list of (pos, pred)
    for h in HORIZONS:
        preds[h] = []

    for start in range(0, len(test_positions), batch_size):
        chunk = test_positions[start:start + batch_size]
        contexts = [torch.tensor(kp[p - CONTEXT:p], dtype=torch.float32) for p in chunk]
        # predict returns tensor (batch, num_quantiles=9, prediction_length)
        out = pipe.predict(contexts, prediction_length=MAX_STEPS)
        out = out.cpu().numpy()
        median = out[:, 4, :]  # квантиль 0.5
        for i, p in enumerate(chunk):
            for h in HORIZONS:
                preds[h].append((p, float(median[i, h - 1])))

    print("\nmetrics (Chronos-Bolt zero-shot vs persistence):")
    for h in HORIZONS:
        y_true, y_pred, y_persist = [], [], []
        for p, pr in preds[h]:
            y_true.append(kp[p + h])
            y_pred.append(pr)
            y_persist.append(kp[p])  # persistence: текущее Kp
        y_true = np.array(y_true); y_pred = snap(np.array(y_pred)); y_persist = np.array(y_persist)
        within = (np.abs(y_pred - y_true) <= TOLERANCE).mean() * 100
        within_p = (np.abs(y_persist - y_true) <= TOLERANCE).mean() * 100
        mae = np.abs(y_pred - y_true).mean()
        mae_p = np.abs(y_persist - y_true).mean()
        print(f"  h={h:2d}: Chronos +/-1.5={within:5.1f}%  MAE={mae:.3f} | persistence +/-1.5={within_p:5.1f}%  MAE={mae_p:.3f}")


if __name__ == "__main__":
    main()
