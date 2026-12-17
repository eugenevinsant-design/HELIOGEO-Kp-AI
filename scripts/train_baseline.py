"""Baseline: LightGBM на лагах ковариат для прогноза Kp.

По одной модели на каждый горизонт h.
Метрики: MAE/RMSE по Kp и детекция шторма (Kp >= 5): precision/recall/F1/AUC.
Разбиение по времени: train <= 2022, val 2023, test 2024-2025.
"""

from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, precision_recall_fscore_support, roc_auc_score

from swxlib.dataset import build_kp_dataset

warnings.filterwarnings("ignore", category=UserWarning)

HORIZONS = (3, 6, 10, 24)
STORM_KP = 5.0


def main() -> None:
    df = build_kp_dataset(range(2014, 2026), horizons=HORIZONS)
    feature_cols = [c for c in df.columns if not c.startswith("kp_t") and c != "kp"]
    year = df.index.year

    train = df[year <= 2022]
    val = df[year == 2023]
    test = df[year >= 2024]
    print(f"train {len(train)}, val {len(val)}, test {len(test)}")
    print(f"features: {len(feature_cols)}")

    for h in HORIZONS:
        target = f"kp_t{h}"
        model = lgb.LGBMRegressor(
            n_estimators=600,
            learning_rate=0.03,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            train[feature_cols], train[target],
            eval_set=[(val[feature_cols], val[target])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        pred = model.predict(test[feature_cols])
        y = test[target]

        mae = mean_absolute_error(y, pred)
        rmse = float(np.sqrt(mean_squared_error(y, pred)))

        # Детекция шторма: Kp >= 5
        y_bin = (y >= STORM_KP).astype(int)
        p_bin = (pred >= STORM_KP).astype(int)
        if y_bin.sum() == 0:
            print(f"\nh={h:2d}  no storm events in test set")
            continue
        prec, rec, f1, _ = precision_recall_fscore_support(y_bin, p_bin, average="binary", zero_division=0)
        try:
            auc = roc_auc_score(y_bin, pred)
        except ValueError:
            auc = float("nan")

        print(f"\nh={h:2d}  MAE={mae:.3f}  RMSE={rmse:.3f}  storm(n={int(y_bin.sum())}): P={prec:.2f} R={rec:.2f} F1={f1:.2f} AUC={auc:.3f}")

    # Важность признаков на горизонте 3 ч (обучаем заново для интерпретации)
    model3 = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, random_state=42, n_jobs=-1, verbose=-1)
    model3.fit(train[feature_cols], train["kp_t3"])
    imp = pd.Series(model3.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\ntop-10 features (h=3):")
    print(imp.head(10).to_string())


if __name__ == "__main__":
    main()
