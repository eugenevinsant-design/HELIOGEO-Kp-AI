"""Эксперимент: сделать Chronos-2 резче на горизонтах 6/10/24.

Варианты выхода из распределения квантилей (21 квантиль):
  median  : q0.5  (индекс 10)
  q80     : индекс 16
  q90     : индекс 18
  blend   : 0.7*median + 0.3*q90
  scale   : mean + 1.3*(median - mean)  (mean по окну прогноза)

Метрики: +/-1.5 Kp, MAE, storm recall (Kp>=5).
"""

from __future__ import annotations

import numpy as np
import torch
from chronos import Chronos2Pipeline

from swxlib.dataset import build_kp_dataset

HORIZONS = (6, 10, 24)
TOLERANCE = 1.5
CONTEXT = 512
MAX_STEPS = 24
TEST_STRIDE = 6
MODEL = "amazon/chronos-2"


def snap(kp: np.ndarray) -> np.ndarray:
    return np.clip(np.round(kp * 3) / 3, 0.0, 9.0)


def metrics(y_true, y_pred):
    within = (np.abs(y_pred - y_true) <= TOLERANCE).mean() * 100
    mae = np.abs(y_pred - y_true).mean()
    yb = y_true >= 5
    pb = y_pred >= 5
    tp = (yb & pb).sum(); fn = (yb & ~pb).sum(); fp = (~yb & pb).sum()
    rec = tp / (tp + fn) * 100 if (tp + fn) else float("nan")
    prec = tp / (tp + fp) * 100 if (tp + fp) else float("nan")
    return within, mae, rec, prec


def main() -> None:
    df = build_kp_dataset(range(2014, 2026), horizons=(24,), lags=None)
    kp = df["kp"].to_numpy(dtype=np.float32)
    year = df.index.year

    positions = np.where(year >= 2024)[0]
    positions = positions[positions >= CONTEXT]
    positions = positions[positions <= len(kp) - MAX_STEPS - 1]
    positions = positions[::TEST_STRIDE]
    print(f"test points: {len(positions)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map=device, dtype=torch.float32)

    variants = ["median", "q80", "q90", "blend", "scale"]
    store = {v: {h: [] for h in HORIZONS} for v in variants}

    batch = 64
    for i in range(0, len(positions), batch):
        chunk = positions[i:i + batch]
        ctx = [torch.tensor(kp[p - CONTEXT:p], dtype=torch.float32) for p in chunk]
        out = pipe.predict(ctx, prediction_length=MAX_STEPS)
        for j, p in enumerate(chunk):
            q = out[j].cpu().numpy() if isinstance(out[j], torch.Tensor) else np.asarray(out[j])
            if q.ndim == 3:
                q = q[0]
            med = q[10, :]
            q80 = q[16, :]
            q90 = q[18, :]
            blend = 0.7 * med + 0.3 * q90
            mean = med.mean()
            scale = mean + 1.3 * (med - mean)
            variants_vals = {"median": med, "q80": q80, "q90": q90, "blend": blend, "scale": scale}
            for h in HORIZONS:
                true = kp[p + h]
                for v in variants:
                    store[v][h].append((true, float(variants_vals[v][h - 1])))

    print("\nрезультаты (вариант | горизонт | +/-1.5% | MAE | storm recall% | storm precision%)")
    for h in HORIZONS:
        print(f"\n--- h={h} ---")
        for v in variants:
            arr = store[v][h]
            yt = np.array([a[0] for a in arr])
            yp = snap(np.array([a[1] for a in arr]))
            within, mae, rec, prec = metrics(yt, yp)
            print(f"  {v:8s}: +/-1.5={within:5.1f}%  MAE={mae:.3f}  storm R={rec:5.1f}%  P={prec:5.1f}%")


if __name__ == "__main__":
    main()
