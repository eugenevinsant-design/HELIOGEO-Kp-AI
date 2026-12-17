"""Полная оценка hybrid-прогноза с разбивкой по классам и периодам.

1) Находит в тесте (2024-2025) тихие / активные / бурные дни.
2) Прогоняет hybrid на всех точках теста.
3) Считает метрики: глобальные (accuracy, F1-micro, ROC-AUC, PR-AUC,
   log-loss, balanced accuracy) и per-class (precision/recall/F1)
   для quiet / active / storm.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, log_loss,
    precision_recall_fscore_support, roc_auc_score, average_precision_score,
)

from swxlib.dataset import build_kp_dataset
from swxlib.forecast_kp import _driver_strength

HORIZONS = (3, 6, 10, 24)
CONTEXT = 512
MAX_STEPS = 24
TEST_STRIDE = 6
MODEL = "amazon/chronos-2"
CLASS_NAMES = ["quiet", "active", "storm"]


def snap(kp):
    return np.clip(np.round(np.asarray(kp) * 3) / 3, 0.0, 9.0)


def to_class(kp):
    kp = np.asarray(kp)
    out = np.zeros_like(kp, dtype=int)
    out[(kp >= 4) & (kp < 5)] = 1
    out[kp >= 5] = 2
    return out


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

    # Собираем прогнозы: для каждого горизонта список (true, pred_hybrid, proba[3])
    data = {h: {"true": [], "pred": [], "proba": []} for h in HORIZONS}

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
            for h in HORIZONS:
                _, q_index = _driver_strength(lbz, lvsw, ldvsw, horizon=h, bz_trend=bz_trend)
                vec = q[:, h - 1]
                pred = float(vec[q_index])
                # вероятности классов по всем квантилям
                cls = to_class(vec)
                proba = np.array([(cls == 0).mean(), (cls == 1).mean(), (cls == 2).mean()])
                data[h]["true"].append(float(kp[p + h]))
                data[h]["pred"].append(pred)
                data[h]["proba"].append(proba)

    
    print("ГЛОБАЛЬНЫЕ МЕТРИКИ ПО ГОРИЗОНТАМ (hybrid)")
    
    for h in HORIZONS:
        yt = np.array(data[h]["true"])
        yp = snap(np.array(data[h]["pred"]))
        proba = np.array(data[h]["proba"])
        yc = to_class(yt)
        pc = to_class(yp)
        acc = accuracy_score(yc, pc)
        bal = balanced_accuracy_score(yc, pc)
        f1m = f1_score(yc, pc, average="micro", zero_division=0)
        within = (np.abs(yp - yt) <= 1.5).mean() * 100
        try:
            roc = roc_auc_score(yc, proba, multi_class="ovr", average="macro")
            pr = average_precision_score(yc, proba, average="macro")
            ll = log_loss(yc, proba, labels=[0, 1, 2])
        except ValueError:
            roc = pr = ll = float("nan")
        print(f"\nh={h}:")
        print(f"  Accuracy={acc:.3f}  BalancedAcc={bal:.3f}  F1-micro={f1m:.3f}")
        print(f"  ROC-AUC={roc:.3f}  PR-AUC={pr:.3f}  LogLoss={ll:.3f}")
        print(f"  Точность в +/-1.5 Kp: {within:.1f}%")

    
    print("МЕТРИКИ ПО КЛАССАМ (per-class) ДЛЯ КАЖДОГО ГОРИЗОНТА")
   
    for h in HORIZONS:
        yt = np.array(data[h]["true"])
        yp = snap(np.array(data[h]["pred"]))
        yc = to_class(yt)
        pc = to_class(yp)
        prec, rec, f1, sup = precision_recall_fscore_support(
            yc, pc, labels=[0, 1, 2], average=None, zero_division=0)
        print(f"\nh={h}:")
        for i, name in enumerate(CLASS_NAMES):
            print(f"  {name:7s}: Precision={prec[i]:.3f}  Recall={rec[i]:.3f}  F1={f1[i]:.3f}  n={sup[i]}")

    # Примеры периодов
    
    print("ПРИМЕРЫ ПЕРИОДОВ В ТЕСТЕ")
    
    test_mask = year >= 2024
    kp_test = pd.Series(kp[test_mask], index=df.index[test_mask])
    daily = kp_test.resample("D").agg(["max", "mean"])
    quiet_days = daily[(daily["max"] < 3)].index[:3]
    active_days = daily[(daily["max"] >= 4) & (daily["max"] < 5)].index[:3]
    storm_days = daily[(daily["max"] >= 5)].index[:5]
    print("\nсамые тихие дни (max Kp<3):")
    for d in quiet_days:
        print(f"  {d.date()}: max={daily.loc[d,'max']:.1f} mean={daily.loc[d,'mean']:.2f}")
    print("\nактивные дни (4<=max<5):")
    for d in active_days:
        print(f"  {d.date()}: max={daily.loc[d,'max']:.1f} mean={daily.loc[d,'mean']:.2f}")
    print("\nбурные дни (max>=5):")
    for d in storm_days:
        print(f"  {d.date()}: max={daily.loc[d,'max']:.1f} mean={daily.loc[d,'mean']:.2f}")


if __name__ == "__main__":
    main()
