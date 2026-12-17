"""Chronos-2: базовые (Bz, Vsw, density) + производные ковариаты.

Производные:
  bz_roll3 : rolling mean Bz по 3 часам (сглаживание, меньше шума)
  dvsw     : производная Vsw (ускорение/сжатие), diff за 1 час

Все признаки считаются ТОЛЬКО из прошлых значений (rolling/diff назад),
без заглядывания в будущее.

Варианты:
  base    : median, 3 базовые ковариаты
  derived : median, 3 базовые + 2 производные
  adaptive: derived + q80 при сильном драйвере
"""

from __future__ import annotations

import numpy as np
import pandas as pd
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

    bz_s = df["bz_gsm"].fillna(0)
    vsw_s = df["speed"].fillna(df["speed"].median())
    den_s = df["density"].fillna(df["density"].median())

    bz = bz_s.to_numpy(dtype=np.float32)
    vsw = vsw_s.to_numpy(dtype=np.float32)
    den = den_s.to_numpy(dtype=np.float32)
    # производные (только прошлое)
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

    variants = ["base", "derived", "adaptive"]
    store = {v: {h: [] for h in HORIZONS} for v in variants}

    batch = 32
    for start in range(0, len(positions), batch):
        chunk = positions[start:start + batch]

        def make_inputs(with_derived: bool):
            out = []
            for p in chunk:
                cov = {
                    "bz": torch.tensor(bz[p - CONTEXT:p], dtype=torch.float32),
                    "vsw": torch.tensor(vsw[p - CONTEXT:p], dtype=torch.float32),
                    "density": torch.tensor(den[p - CONTEXT:p], dtype=torch.float32),
                }
                if with_derived:
                    cov["bz_roll3"] = torch.tensor(bz_roll3[p - CONTEXT:p], dtype=torch.float32)
                    cov["dvsw"] = torch.tensor(dvsw[p - CONTEXT:p], dtype=torch.float32)
                out.append({
                    "target": torch.tensor(kp[p - CONTEXT:p], dtype=torch.float32),
                    "past_covariates": cov,
                })
            return out

        out_base = pipe.predict(make_inputs(False), prediction_length=MAX_STEPS, cross_learning=True)
        out_der = pipe.predict(make_inputs(True), prediction_length=MAX_STEPS, cross_learning=True)

        for j, p in enumerate(chunk):
            qb = out_base[j].cpu().numpy() if isinstance(out_base[j], torch.Tensor) else np.asarray(out_base[j])
            qd = out_der[j].cpu().numpy() if isinstance(out_der[j], torch.Tensor) else np.asarray(out_der[j])
            if qb.ndim == 3: qb = qb[0]
            if qd.ndim == 3: qd = qd[0]
            med_base = qb[10, :]
            med_der = qd[10, :]
            q80_der = qd[16, :]
            last_bz = bz[p - 1]
            last_vsw = vsw[p - 1]
            strong = (last_bz < -5) or (last_vsw > 600)
            adaptive = np.where(np.full(MAX_STEPS, strong), q80_der, med_der)
            for h in HORIZONS:
                true = kp[p + h]
                store["base"][h].append((true, float(med_base[h - 1])))
                store["derived"][h].append((true, float(med_der[h - 1])))
                store["adaptive"][h].append((true, float(adaptive[h - 1])))

    print("\nрезультаты (вариант | горизонт | +/-1.5% | MAE | storm R% | storm P%)")
    for h in HORIZONS:
        print(f"\n--- h={h} ---")
        for v in variants:
            arr = store[v][h]
            yt = np.array([a[0] for a in arr])
            yp = snap(np.array([a[1] for a in arr]))
            within, mae, rec, prec = metrics(yt, yp)
            print(f"  {v:9s}: +/-1.5={within:5.1f}%  MAE={mae:.3f}  storm R={rec:5.1f}%  P={prec:5.1f}%")


if __name__ == "__main__":
    main()
