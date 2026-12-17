"""Chronos-2 с past-covariates (Bz, Vsw, density) + адаптивная резкость.

Честно: подаём ТОЛЬКО прошлые значения ковариат (past_covariates),
будущие не знаем. Сравниваем варианты:
  - median_nocov   : только Kp, медиана (базовая линия)
  - median_cov     : Kp + past covariates, медиана
  - adaptive       : covariates + медиана; если последний Bz<-5 или Vsw>600,
                     берём q80 (резкость там, где есть драйвер)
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
    bz = df["bz_gsm"].fillna(0).to_numpy(dtype=np.float32)
    vsw = df["speed"].fillna(df["speed"].median()).to_numpy(dtype=np.float32)
    den = df["density"].fillna(df["density"].median()).to_numpy(dtype=np.float32)
    by = df["by_gse"].fillna(0).to_numpy(dtype=np.float32)
    bx = df["bx_gse"].fillna(0).to_numpy(dtype=np.float32)
    bt = df["bt"].fillna(0).to_numpy(dtype=np.float32)
    dst = df["dst"].fillna(0).to_numpy(dtype=np.float32)
    year = df.index.year

    positions = np.where(year >= 2024)[0]
    positions = positions[positions >= CONTEXT]
    positions = positions[positions <= len(kp) - MAX_STEPS - 1]
    positions = positions[::TEST_STRIDE]
    print(f"test points: {len(positions)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map=device, dtype=torch.float32)

    variants = ["median_nocov", "median_cov", "adaptive"]
    store = {v: {h: [] for h in HORIZONS} for v in variants}

    batch = 32
    for start in range(0, len(positions), batch):
        chunk = positions[start:start + batch]
        # без ковариат
        ctx_plain = [torch.tensor(kp[p - CONTEXT:p], dtype=torch.float32) for p in chunk]
        out_plain = pipe.predict(ctx_plain, prediction_length=MAX_STEPS)
        # с past covariates
        ctx_cov = [
            {
                "target": torch.tensor(kp[p - CONTEXT:p], dtype=torch.float32),
                "past_covariates": {
                    "bz": torch.tensor(bz[p - CONTEXT:p], dtype=torch.float32),
                    "vsw": torch.tensor(vsw[p - CONTEXT:p], dtype=torch.float32),
                    "density": torch.tensor(den[p - CONTEXT:p], dtype=torch.float32),
                    "by": torch.tensor(by[p - CONTEXT:p], dtype=torch.float32),
                    "bx": torch.tensor(bx[p - CONTEXT:p], dtype=torch.float32),
                    "bt": torch.tensor(bt[p - CONTEXT:p], dtype=torch.float32),
                    "dst": torch.tensor(dst[p - CONTEXT:p], dtype=torch.float32),
                },
            }
            for p in chunk
        ]
        out_cov = pipe.predict(ctx_cov, prediction_length=MAX_STEPS, cross_learning=True)

        for j, p in enumerate(chunk):
            qp = out_plain[j].cpu().numpy() if isinstance(out_plain[j], torch.Tensor) else np.asarray(out_plain[j])
            qc = out_cov[j].cpu().numpy() if isinstance(out_cov[j], torch.Tensor) else np.asarray(out_cov[j])
            if qp.ndim == 3: qp = qp[0]
            if qc.ndim == 3: qc = qc[0]
            med_plain = qp[10, :]
            med_cov = qc[10, :]
            q80_cov = qc[16, :]
            # адаптивная резкость по последнему драйверу
            last_bz = bz[p - 1]
            last_vsw = vsw[p - 1]
            strong = (last_bz < -5) or (last_vsw > 600)
            adaptive = np.where(np.full(MAX_STEPS, strong), q80_cov, med_cov)
            for h in HORIZONS:
                true = kp[p + h]
                store["median_nocov"][h].append((true, float(med_plain[h - 1])))
                store["median_cov"][h].append((true, float(med_cov[h - 1])))
                store["adaptive"][h].append((true, float(adaptive[h - 1])))

    print("\nрезультаты (вариант | горизонт | +/-1.5% | MAE | storm R% | storm P%)")
    for h in HORIZONS:
        print(f"\n--- h={h} ---")
        for v in variants:
            arr = store[v][h]
            yt = np.array([a[0] for a in arr])
            yp = snap(np.array([a[1] for a in arr]))
            within, mae, rec, prec = metrics(yt, yp)
            print(f"  {v:13s}: +/-1.5={within:5.1f}%  MAE={mae:.3f}  storm R={rec:5.1f}%  P={prec:5.1f}%")


if __name__ == "__main__":
    main()
