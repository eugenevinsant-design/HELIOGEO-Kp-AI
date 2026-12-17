"""Ряды Kp: факт + прогноз (hybrid/median/LGBM) + значимые драйверы.

Источник прогнозов — data/plots/rigorous_cache.npz (валид/test строки с 21 квантилем)
и data/plots/lgb_predictions.npz (LightGBM на тех же точках).
Факт и драйверы (Bz, Vsw, Np) — из swxlib.dataset.build_kp_dataset.

Пример:
    py -3.13 scripts/plot_series.py --model hybrid --h 3 --period test
    py -3.13 scripts/plot_series.py --model median --h 6 --period 2024-05-08:2024-05-13
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from swxlib.dataset import build_kp_dataset
from swxlib.forecast_kp import _driver_strength

HORIZONS = (3, 6, 10, 24)
MEDIAN_INDEX = 10
CACHE = Path("data/plots/rigorous_cache.npz")
LGB_CACHE = Path("data/plots/lgb_predictions.npz")
PLOT_DIR = Path("data/plots")


def snap(x):
    return np.clip(np.round(np.asarray(x) * 3) / 3, 0.0, 9.0)


def q_index(bz, vsw, dvsw, bz_trend, h):
    _, qi = _driver_strength(float(bz), float(vsw), float(dvsw), horizon=h, bz_trend=float(bz_trend))
    return qi


def load_forecasts(model: str, h: int):
    z = np.load(CACHE, allow_pickle=True)
    rows_test = list(z["test_rows"])
    rows_val = list(z["val_rows"])
    kp_test = z["test_kp"]
    kp_val = z["val_kp"]

    if model == "lgbm":
        if not LGB_CACHE.exists():
            raise SystemExit("нет data/plots/lgb_predictions.npz — сначала scripts/lgb_predictions.py")
        lz = np.load(LGB_CACHE)
        pred_test = snap(lz[f"lgb_h{h}"])
        pred_val = snap(lz[f"lgb_val_h{h}"]) if f"lgb_val_h{h}" in lz else None
        return {
            "test": {"rows": rows_test, "kp": kp_test, "pred": pred_test, "p": np.array([r["p"] for r in rows_test])},
            "val": {"rows": rows_val, "kp": kp_val, "pred": pred_val,
                    "p": np.array([r["p"] for r in rows_val])} if pred_val is not None else None,
        }

    def make(rows, kp):
        pred = []
        for r in rows:
            if model == "median":
                pred.append(float(r["q"][MEDIAN_INDEX, h - 1]))
            elif model == "hybrid":
                qi = q_index(r["bz"], r["vsw"], r["dvsw"], r.get("bz_trend", 0.0), h)
                pred.append(float(r["q"][qi, h - 1]))
            else:
                raise SystemExit(f"неизвестная модель: {model}")
        return {"rows": rows, "kp": kp, "pred": snap(np.array(pred)),
                "p": np.array([r["p"] for r in rows])}

    return {"test": make(rows_test, kp_test), "val": make(rows_val, kp_val)}


def resolve_period(period: str, split: dict) -> tuple[pd.Timestamp, pd.Timestamp, str]:
    if period in ("test", "val"):
        p = split[period]["p"]
        ts = split[period]["rows"]
        # время точек берём из индекса датасета по индексу p
        return None, None, period
    if ":" in period:
        a, b = period.split(":", 1)
        return pd.Timestamp(a), pd.Timestamp(b), "range"
    raise SystemExit("--period: test | val | YYYY-MM-DD:YYYY-MM-DD")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["hybrid", "median", "lgbm"], default="hybrid")
    ap.add_argument("--h", type=int, choices=list(HORIZONS), default=3)
    ap.add_argument("--period", default="test", help="test | val | YYYY-MM-DD:YYYY-MM-DD")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    h = args.h

    split = load_forecasts(args.model, h)
    df = build_kp_dataset(range(2014, 2026), horizons=(24,), lags=None)
    kp = df["kp"].to_numpy(dtype=np.float32)
    idx = df.index

    if args.period in ("test", "val"):
        part = split[args.period]
        if part is None:
            raise SystemExit(f"нет предсказаний для {args.period} (LGBM val отсутствует)")
        pos = part["p"]
        y_true = np.array([kp[p + h] for p in pos], dtype=float)
        y_pred = part["pred"]
        ts = idx[pos]
        title_period = args.period
    else:
        t0, t1, _ = resolve_period(args.period, split)
        # объединяем val+test предсказания для произвольного окна
        rows, preds = [], []
        for key in ("val", "test"):
            part = split[key]
            if part is None:
                continue
            rows.extend(part["p"].tolist())
            preds.extend(part["pred"].tolist())
        if not rows:
            raise SystemExit("нет предсказаний ни в val, ни в test")
        all_p = np.array(rows, dtype=int)
        all_pred = np.array(preds, dtype=float)
        m = (idx[all_p] >= t0) & (idx[all_p] <= t1)
        if not m.any():
            raise SystemExit(f"в окне {args.period} нет точек прогноза")
        pos = all_p[m]
        y_pred = all_pred[m]
        y_true = np.array([kp[p + h] for p in pos], dtype=float)
        ts = idx[pos]
        title_period = args.period

    order = np.argsort(pos)
    pos, y_true, y_pred, ts = pos[order], y_true[order], y_pred[order], ts[order]

    bz = df["bz_gsm"].fillna(0).to_numpy(dtype=np.float32)
    vsw = df["speed"].fillna(df["speed"].median()).to_numpy(dtype=np.float32)
    den = df["density"].fillna(df["density"].median()).to_numpy(dtype=np.float32)

    fig, axes = plt.subplots(4, 1, figsize=(15, 11), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1, 1, 1]})

    ax = axes[0]
    ax.plot(ts, y_true, "k-", lw=1.6, label="fact Kp")
    ax.plot(ts, y_pred, color="tab:orange" if args.model == "hybrid" else "tab:blue",
            lw=1.2, label=f"{args.model} h={h}")
    ax.axhline(5, color="red", ls=":", lw=1, alpha=0.6, label="Kp=5 (G1)")
    ax.axhline(7, color="darkred", ls=":", lw=1, alpha=0.6, label="Kp=7 (G3)")
    err = np.abs(y_pred - y_true)
    ax.set_title(f"Kp fact vs {args.model} (h={h}) | {title_period} | "
                 f"MAE={err.mean():.2f}, ±0.5={100*(err<=0.5).mean():.1f}%, n={len(pos)}")
    ax.set_ylabel("Kp")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left", ncol=2)

    axes[1].plot(ts, bz[pos], color="tab:purple", lw=0.9)
    axes[1].axhline(0, color="gray", lw=0.6)
    axes[1].set_ylabel("Bz GSM, nT")
    axes[1].grid(alpha=0.3)

    axes[2].plot(ts, vsw[pos], color="tab:green", lw=0.9)
    axes[2].set_ylabel("Vsw, km/s")
    axes[2].grid(alpha=0.3)

    axes[3].plot(ts, den[pos], color="tab:brown", lw=0.9)
    axes[3].set_ylabel("Np, cm$^{-3}$")
    axes[3].set_xlabel("time (UTC)")
    axes[3].grid(alpha=0.3)

    fig.tight_layout()
    out = Path(args.out) if args.out else PLOT_DIR / f"series_{args.model}_h{h}_{title_period.replace(':', '_')}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
