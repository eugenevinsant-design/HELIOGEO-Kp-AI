"""Chronos-2 zero-shot прогноз Kp на горизонтах 3/6/10/24 ч.

Вариант A: только ряд Kp (без ковариат) — честное сравнение архитектур
с Chronos-Bolt и LightGBM. Выход модели: (n_quantiles=21, prediction_length),
медиана — индекс 10.
"""

from __future__ import annotations

import numpy as np
import torch
from chronos import Chronos2Pipeline

from swxlib.dataset import build_kp_dataset

HORIZONS = (3, 6, 10, 24)
TOLERANCE = 1.5
CONTEXT = 512
MAX_STEPS = 24
TEST_STRIDE = 6
MODEL = "amazon/chronos-2"
MEDIAN_IDX = 10  # 21 квантиль -> медиана в центре


def snap(kp: np.ndarray) -> np.ndarray:
    return np.clip(np.round(kp * 3) / 3, 0.0, 9.0)


def main() -> None:
    df = build_kp_dataset(range(2014, 2026), horizons=(24,), lags=None)
    kp = df["kp"].to_numpy(dtype=np.float32)
    year = df.index.year

    test_positions = np.where(year >= 2024)[0]
    test_positions = test_positions[test_positions >= CONTEXT]
    test_positions = test_positions[test_positions <= len(kp) - MAX_STEPS - 1]
    test_positions = test_positions[::TEST_STRIDE]
    print(f"test points: {len(test_positions)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map=device, dtype=torch.float32)

    batch_size = 64
    preds = {h: [] for h in HORIZONS}

    for start in range(0, len(test_positions), batch_size):
        chunk = test_positions[start:start + batch_size]
        contexts = [torch.tensor(kp[p - CONTEXT:p], dtype=torch.float32) for p in chunk]
        out = pipe.predict(contexts, prediction_length=MAX_STEPS)
        # out: list[Tensor], каждый (n_quantiles=21, MAX_STEPS)
        for i, p in enumerate(chunk):
            q = out[i].cpu().numpy() if isinstance(out[i], torch.Tensor) else np.asarray(out[i])
            if q.ndim == 3:
                q = q[0]
            median = q[MEDIAN_IDX, :]
            for h in HORIZONS:
                preds[h].append((p, float(median[h - 1])))

    print("\nmetrics (Chronos-2 zero-shot):")
    for h in HORIZONS:
        y_true, y_pred, y_persist = [], [], []
        for p, pr in preds[h]:
            y_true.append(kp[p + h])
            y_pred.append(pr)
            y_persist.append(kp[p])
        y_true = np.array(y_true); y_pred = snap(np.array(y_pred)); y_persist = np.array(y_persist)
        within = (np.abs(y_pred - y_true) <= TOLERANCE).mean() * 100
        within_p = (np.abs(y_persist - y_true) <= TOLERANCE).mean() * 100
        mae = np.abs(y_pred - y_true).mean()
        mae_p = np.abs(y_persist - y_true).mean()
        print(f"  h={h:2d}: Chronos2 +/-1.5={within:5.1f}%  MAE={mae:.3f} | persistence +/-1.5={within_p:5.1f}%  MAE={mae_p:.3f}")


if __name__ == "__main__":
    main()
