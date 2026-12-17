"""Графики: сравнение моделей на реальной буре + структура драйверов.

1) Находит самую сильную бурю в 2024-2025.
2) Рисует факт Kp и прогнозы LightGBM / Chronos-2 / Chronos-Bolt / persistence
   на горизонтах 3/6/10/24 ч в окне вокруг бури.
3) Рисует Kp и драйверы (Vsw, Bz, density) на том же окне.
"""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline, ChronosBoltPipeline

from swxlib.dataset import build_kp_dataset

HORIZONS = (3, 6, 10, 24)
CONTEXT = 512
PLOT_DIR = Path("data/plots")


def snap(kp: np.ndarray) -> np.ndarray:
    return np.clip(np.round(kp * 3) / 3, 0.0, 9.0)


def find_storm_window(kp: pd.Series, year_min: int = 2024) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Найти окно вокруг самой сильной бури (Kp>=6) в тесте."""
    test = kp[kp.index.year >= year_min]
    if (test >= 6).any():
        peak = test.idxmax()
    elif (test >= 5).any():
        peak = test.idxmax()
    else:
        peak = test.idxmax()
    start = peak - pd.Timedelta(hours=48)
    end = peak + pd.Timedelta(hours=48)
    return start, end


def main() -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    df = build_kp_dataset(range(2014, 2026), horizons=HORIZONS)
    kp = df["kp"]
    year = df.index.year

    start, end = find_storm_window(kp)
    print(f"storm window: {start} .. {end}")
    print(f"max Kp in window: {kp.loc[start:end].max()}")

    # --- LightGBM (обучение как раньше) ---
    feature_cols = [c for c in df.columns if not c.startswith("kp_t") and c != "kp"]
    train = df[year <= 2022]
    lgbm_preds = {}
    for h in HORIZONS:
        m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31,
                              subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1)
        m.fit(train[feature_cols], train[f"kp_t{h}"])
        window = df.loc[start:end]
        lgbm_preds[h] = pd.Series(snap(m.predict(window[feature_cols])), index=window.index)

    # --- Chronos: прогон на точках окна (шаг 1 час) ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    positions = np.where((df.index >= start) & (df.index <= end))[0]
    positions = positions[(positions >= CONTEXT) & (positions <= len(kp) - 25)]
    print(f"chronos points in window: {len(positions)}")

    bolt = ChronosBoltPipeline.from_pretrained("amazon/chronos-bolt-base", device_map=device, dtype=torch.float32)
    c2 = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=device, dtype=torch.float32)
    kp_arr = kp.to_numpy(dtype=np.float32)

    bolt_preds = {h: {} for h in HORIZONS}
    c2_preds = {h: {} for h in HORIZONS}

    batch = 64
    for i in range(0, len(positions), batch):
        chunk = positions[i:i + batch]
        ctx = [torch.tensor(kp_arr[p - CONTEXT:p], dtype=torch.float32) for p in chunk]

        out_b = bolt.predict(ctx, prediction_length=24).cpu().numpy()
        mb = out_b[:, 4, :]  # медиана Bolt
        out_c = c2.predict(ctx, prediction_length=24)
        for j, p in enumerate(chunk):
            ts = df.index[p]
            q = out_c[j].cpu().numpy() if isinstance(out_c[j], torch.Tensor) else np.asarray(out_c[j])
            if q.ndim == 3:
                q = q[0]
            mc = q[10, :]  # медиана Chronos-2
            for h in HORIZONS:
                bolt_preds[h][ts] = float(mb[j, h - 1])
                c2_preds[h][ts] = float(mc[h - 1])

    persist = {h: kp.loc[start:end] for h in HORIZONS}

    # --- График 1: модели по горизонтам ---
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharex=True)
    for ax, h in zip(axes.flat, HORIZONS):
        idx = df.loc[start:end].index
        ax.plot(idx, kp.loc[start:end].to_numpy(), "k-", lw=2, label="fact Kp")
        ax.plot(idx, persist[h].reindex(idx).to_numpy(), "--", color="gray", lw=1, label="persistence")
        ax.plot(idx, lgbm_preds[h].reindex(idx).to_numpy(), color="tab:green", lw=1.5, label="LightGBM")
        bs = pd.Series(bolt_preds[h]).reindex(idx)
        cs = pd.Series(c2_preds[h]).reindex(idx)
        ax.plot(idx, snap(bs.to_numpy()), color="tab:orange", lw=1.2, label="Chronos-Bolt")
        ax.plot(idx, snap(cs.to_numpy()), color="tab:blue", lw=1.2, label="Chronos-2")
        ax.axhline(5, color="red", ls=":", lw=1, alpha=0.6)
        ax.set_title(f"horizon h={h} h")
        ax.set_ylabel("Kp")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(f"Storm comparison {start.date()} .. {end.date()} (red line = storm Kp>=5)")
    fig.tight_layout()
    out1 = PLOT_DIR / "storm_model_compare.png"
    fig.savefig(out1, dpi=130)
    plt.close(fig)
    print(f"saved {out1}")

    # --- График 2: драйверы ---
    win = df.loc[start:end]
    fig, axes = plt.subplots(4, 1, figsize=(16, 11), sharex=True)
    axes[0].plot(win.index, win["kp"], "k-", lw=1.5)
    axes[0].set_ylabel("Kp")
    axes[0].axhline(5, color="red", ls=":", lw=1)
    axes[0].grid(alpha=0.3)
    axes[0].set_title("drivers vs Kp (same window)")
    axes[1].plot(win.index, win["speed"], color="tab:purple", lw=1)
    axes[1].set_ylabel("Vsw km/s")
    axes[1].grid(alpha=0.3)
    axes[2].plot(win.index, win["bz_gsm"], color="tab:red", lw=1)
    axes[2].set_ylabel("Bz GSM nT")
    axes[2].axhline(0, color="k", lw=0.5)
    axes[2].grid(alpha=0.3)
    axes[3].plot(win.index, win["density"], color="tab:cyan", lw=1)
    axes[3].set_ylabel("density p/cc")
    axes[3].grid(alpha=0.3)
    fig.tight_layout()
    out2 = PLOT_DIR / "storm_drivers.png"
    fig.savefig(out2, dpi=130)
    plt.close(fig)
    print(f"saved {out2}")


if __name__ == "__main__":
    main()
