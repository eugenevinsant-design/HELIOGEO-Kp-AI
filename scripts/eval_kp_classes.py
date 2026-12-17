"""Разбор прогноза Kp по классам (тишина/активность/шторм) + точность уровня.

Классы по NOAA G-scale:
  quiet  : Kp < 4
  active : 4 <= Kp < 5
  storm  : Kp >= 5

Модель регрессионная: предсказание округляем к ближайшему значению
сетки Kp (шаг 1/3), затем биннем в классы.
"""

from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from swxlib.dataset import build_kp_dataset

warnings.filterwarnings("ignore", category=UserWarning)

HORIZONS = (3, 6, 10, 24)
CLASS_NAMES = ["quiet", "active", "storm"]


def to_class(kp: np.ndarray) -> np.ndarray:
    """Kp -> класс 0/1/2 (quiet/active/storm)."""
    out = np.zeros_like(kp, dtype=int)
    out[(kp >= 4) & (kp < 5)] = 1
    out[kp >= 5] = 2
    return out


def snap_to_grid(kp: np.ndarray) -> np.ndarray:
    """Округлить к ближайшему значению сетки Kp (0, 0.33, 0.67, 1.0 ...)."""
    # Kp в данных уже на сетке, регрессия даёт произвольные значения
    # Сетка: значения вида k/3, округлённые до 1 знака (0.0, 0.3, 0.7, 1.0, ...)
    steps = np.round(kp * 3) / 3
    return np.clip(steps, 0.0, 9.0)


def main() -> None:
    df = build_kp_dataset(range(2014, 2026), horizons=HORIZONS)
    feature_cols = [c for c in df.columns if not c.startswith("kp_t") and c != "kp"]
    year = df.index.year
    train = df[year <= 2022]
    val = df[year == 2023]
    test = df[year >= 2024]

    for h in HORIZONS:
        target = f"kp_t{h}"
        model = lgb.LGBMRegressor(
            n_estimators=600, learning_rate=0.03, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1,
        )
        model.fit(train[feature_cols], train[target], eval_set=[(val[feature_cols], val[target])],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
        pred_raw = model.predict(test[feature_cols])
        pred = snap_to_grid(pred_raw)
        y = test[target].to_numpy()

        # Точность уровня Kp
        exact = (np.abs(pred - y) < 0.01).mean() * 100
        within1 = (np.abs(pred - y) <= 1.0).mean() * 100
        within_half = (np.abs(pred - y) <= 0.34).mean() * 100

        # Confusion matrix по классам
        yc = to_class(y)
        pc = to_class(pred)
        cm = confusion_matrix(yc, pc, labels=[0, 1, 2])

        print(f"\n{'=' * 60}\nh={h} ч")
        print(f"exact Kp: {exact:5.1f}%   within ±0.33: {within_half:5.1f}%   within ±1.0: {within1:5.1f}%")
        print(f"\nconfusion matrix (rows=факт, cols=прогноз):")
        print(f"{'':10s}" + "".join(f"{c:>10s}" for c in CLASS_NAMES))
        for i, name in enumerate(CLASS_NAMES):
            row = "".join(f"{cm[i, j]:10d}" for j in range(3))
            print(f"{name:10s}{row}")
        # Доля верных по каждому фактическому классу (recall)
        print("recall по классам:", end=" ")
        for i, name in enumerate(CLASS_NAMES):
            total = cm[i].sum()
            rec = cm[i, i] / total * 100 if total else float("nan")
            print(f"{name}={rec:.1f}% (n={total})", end="  ")
        print()


if __name__ == "__main__":
    main()
