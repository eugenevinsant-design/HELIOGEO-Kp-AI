"""Оценка гибридного прогноза (адаптивный квантиль по силе драйвера) на всём тесте.

Сравниваем:
  median  : всегда q50 (базовая линия)
  hybrid  : q50/q80/q90 в зависимости от Bz, Vsw, dVsw на момент t
"""

from __future__ import annotations

import numpy as np
import torch
from chronos import Chronos2Pipeline

from swxlib.dataset import build_kp_dataset
from swxlib.forecast_kp import _driver_strength

HORIZONS = (3, 6, 10, 24)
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
    bz_s = df["bz_gsm"].fillna(0)
    vsw_s = df["speed"].fillna(df["speed"].median())
    den_s = df["density"].fillna(df["density"].median())
    bz = bz_s.to_numpy(dtype=np.float32)
    vsw = vsw_s.to_numpy(dtype=np.float32)
    den = den_s.to_numpy(dtype=np.float32)
    bz_roll3 = bz_s.rolling(3, min_periods=1).mean().to_numpy(dtype=np.float32)
    dvsw = vsw_s.diff().fillna(0).clip(-100, 100).to_numpy(dtype=np.float32)
    year = df.index.year

    positions = np.where(year >= 2024)[0]
    positions = positions[positions >= CONTEXT]
    positions = positions[positions <= len(kp) - MAX_STEPS - 1]
    positions = positions[::TEST_STRIDE]
    print(f"test points: {len(positions)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map=device, dtype=torch.float32)

    variants = ["median", "hybrid"]
    store = {v: {h: [] for h in HORIZONS} for v in variants}
    strength_counts = {}

    batch = 32
    for start in range(0, len(positions), batch):
        chunk = positions[start:start + batch]
        inputs = [{
            "target": torch.tensor(kp[p - CONTEXT:p], dtype=torch.float32),
            "past_covariates": {
                "bz": torch.tensor(bz[p - CONTEXT:p], dtype=torch.float32),
                "vsw": torch.tensor(vsw[p - CONTEXT:p], dtype=torch.float32),
                "density": torch.tensor(den[p - CONTEXT:p], dtype=torch.float32),
                "bz_roll3": torch.tensor(bz_roll3[p - CONTEXT:p], dtype=torch.float32),
                "dvsw": torch.tensor(dvsw[p - CONTEXT:p], dtype=torch.float32),
            },
        } for p in chunk]
        out = pipe.predict(inputs, prediction_length=MAX_STEPS)

        for j, p in enumerate(chunk):
            q = out[j].cpu().numpy() if isinstance(out[j], torch.Tensor) else np.asarray(out[j])
            if q.ndim == 3:
                q = q[0]
            lbz = float(bz[p - 1])
            lvsw = float(vsw[p - 1])
            ldvsw = float(dvsw[p - 1])
            bz_trend = float(bz[p - 1] - bz[p - 4]) if p >= 4 else 0.0
            strength, _ = _driver_strength(lbz, lvsw, ldvsw, horizon=3, bz_trend=bz_trend)
            strength_counts[strength] = strength_counts.get(strength, 0) + 1
            for h in HORIZONS:
                _, q_index = _driver_strength(lbz, lvsw, ldvsw, horizon=h, bz_trend=bz_trend)
                true = kp[p + h]
                store["median"][h].append((true, float(q[10, h - 1])))
                store["hybrid"][h].append((true, float(q[q_index, h - 1])))

    print("распределение силы драйвера:", strength_counts)
    print("\nрезультаты (вариант | горизонт | +/-1.5% | MAE | storm R% | storm P%)")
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
