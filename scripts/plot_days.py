"""Графики прогноза hybrid на трёх типах погоды: тишина / активность / буря."""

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

DAYS = [
    ("2024-01-05", "quiet (max 2.0)"),
    ("2024-02-11", "active (max 4.3)"),
    ("2024-03-24", "storm G4 (max 8.3)"),
]


def snap(kp):
    return np.clip(np.round(np.asarray(kp) * 3) / 3, 0.0, 9.0)


def main() -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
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

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map=device, dtype=torch.float32)

    fig, axes = plt.subplots(1, 3, figsize=(21, 6), sharey=True)

    for ax, (day_str, title) in zip(axes, DAYS):
        center = pd.Timestamp(day_str)
        start = center - pd.Timedelta(hours=12)
        end = center + pd.Timedelta(hours=36)

        positions = np.where((df.index >= start) & (df.index <= end))[0]
        positions = positions[(positions >= CONTEXT) & (positions <= len(kp) - 25)]

        preds = {h: {} for h in HORIZONS}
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
                lbz = float(bz[p - 1]); lvsw = float(vsw[p - 1]); ldvsw = float(dvsw[p - 1])
                bz_trend = float(bz[p - 1] - bz[p - 4]) if p >= 4 else 0.0
                ts = df.index[p]
                for h in HORIZONS:
                    _, q_index = _driver_strength(lbz, lvsw, ldvsw, horizon=h, bz_trend=bz_trend)
                    preds[h][ts] = float(q[q_index, h - 1])

        idx = df.loc[start:end].index
        ax.plot(idx, kp[df.index.get_indexer(idx)], "k-", lw=2, label="fact Kp")
        colors = {3: "tab:green", 6: "tab:blue", 10: "tab:orange", 24: "tab:red"}
        for h in HORIZONS:
            s = pd.Series(preds[h]).reindex(idx)
            ax.plot(idx, snap(s.to_numpy()), color=colors[h], lw=1.2, label=f"h={h}h")
        ax.axhline(5, color="red", ls=":", lw=1, alpha=0.6)
        ax.axvline(center, color="gray", ls="--", lw=0.8, alpha=0.5)
        ax.set_title(title)
        ax.set_ylabel("Kp")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
        ax.tick_params(axis="x", rotation=30, labelsize=8)

    fig.suptitle("Chronos-2 hybrid forecast on different weather types")
    fig.tight_layout()
    out = PLOT_DIR / "final_weather_types.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
