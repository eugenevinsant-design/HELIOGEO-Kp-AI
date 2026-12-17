"""Финальные графики:
1) сводка моделей по горизонтам (точность +/-1.5 и storm recall)
2) гибрид vs медиана на буре G5 + драйверы
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline

from swxlib.dataset import build_kp_dataset
from swxlib.forecast_kp import _driver_strength

HORIZONS = (3, 6, 10, 24)
CONTEXT = 512
MAX_STEPS = 24
PLOT_DIR = Path("data/plots")
MODEL = "amazon/chronos-2"

# Зафиксированные результаты экспериментов (тест 2024-2025, 2872 точки)
SUMMARY = {
    "horizons": [3, 6, 10, 24],
    "persistence": {"acc": [91.4, 82.7, 77.8, 69.7], "recall": [0, 0, 0, 0]},
    "lightgbm": {"acc": [93.0, 89.0, 85.9, 80.1], "recall": [32, 12, 1, 0]},
    "chronos2_median": {"acc": [91.0, 85.3, 82.1, 75.3], "recall": [47.7, 26.0, 18.8, 8.9]},
    "chronos2_hybrid": {"acc": [89.1, 82.1, 77.9, 70.1], "recall": [63.3, 43.1, 31.2, 18.7]},
}


def snap(kp: np.ndarray) -> np.ndarray:
    return np.clip(np.round(kp * 3) / 3, 0.0, 9.0)


def plot_summary() -> None:
    h = SUMMARY["horizons"]
    names = ["persistence", "lightgbm", "chronos2_median", "chronos2_hybrid"]
    labels = ["Persistence", "LightGBM", "Chronos-2 (median)", "Chronos-2 (hybrid)"]
    colors = ["gray", "tab:green", "tab:blue", "tab:orange"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    x = np.arange(len(h))
    w = 0.2
    for i, (n, lab, c) in enumerate(zip(names, labels, colors)):
        axes[0].bar(x + i * w, SUMMARY[n]["acc"], w, label=lab, color=c)
        axes[1].bar(x + i * w, SUMMARY[n]["recall"], w, label=lab, color=c)
    axes[0].set_title("Accuracy within +/-1.5 Kp (test 2024-2025)")
    axes[1].set_title("Storm recall (Kp >= 5)")
    for ax in axes:
        ax.set_xticks(x + 1.5 * w)
        ax.set_xticklabels([f"{hh} h" for hh in h])
        ax.set_ylabel("%")
        ax.grid(alpha=0.3, axis="y")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    out = PLOT_DIR / "final_summary.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"saved {out}")


def plot_storm_hybrid() -> None:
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

    start = pd.Timestamp("2024-05-09")
    end = pd.Timestamp("2024-05-13")
    positions = np.where((df.index >= start) & (df.index <= end))[0]
    positions = positions[(positions >= CONTEXT) & (positions <= len(kp) - 25)]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map=device, dtype=torch.float32)

    med_pred = {h: {} for h in HORIZONS}
    hyb_pred = {h: {} for h in HORIZONS}
    strength_by_t = {}

    batch = 32
    for i in range(0, len(positions), batch):
        chunk = positions[i:i + batch]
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
            ts = df.index[p]
            strength_by_t[ts] = strength
            for h in HORIZONS:
                _, q_index = _driver_strength(lbz, lvsw, ldvsw, horizon=h, bz_trend=bz_trend)
                med_pred[h][ts] = float(q[10, h - 1])
                hyb_pred[h][ts] = float(q[q_index, h - 1])

    fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharex=True)
    idx = df.loc[start:end].index
    for ax, h in zip(axes.flat, HORIZONS):
        ax.plot(idx, kp[df.index.get_indexer(idx)], "k-", lw=2, label="fact Kp")
        ax.plot(idx, snap(pd.Series(med_pred[h]).reindex(idx).to_numpy()), color="tab:blue", lw=1.3, label="median")
        ax.plot(idx, snap(pd.Series(hyb_pred[h]).reindex(idx).to_numpy()), color="tab:orange", lw=1.3, label="hybrid")
        # подсветка зон с сильным драйвером
        strong_ts = [t for t in idx if strength_by_t.get(t) in ("strong", "extreme")]
        for t in strong_ts:
            ax.axvspan(t, t + pd.Timedelta(hours=1), color="red", alpha=0.08)
        ax.axhline(5, color="red", ls=":", lw=1, alpha=0.6)
        ax.set_title(f"horizon h={h} h")
        ax.set_ylabel("Kp")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("Chronos-2 on storm G5: median vs hybrid (red shading = strong driver)")
    fig.tight_layout()
    out = PLOT_DIR / "final_hybrid_storm.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"saved {out}")


def main() -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    plot_summary()
    plot_storm_hybrid()


if __name__ == "__main__":
    main()
