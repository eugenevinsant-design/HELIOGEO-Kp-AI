"""LightGBM baseline в отдельном процессе (без torch/CUDA — избегаем конфликта OpenMP).

Обучает модели на 2014-2022 и сохраняет предсказания на тестовые индексы,
которые берутся из кэша предсказаний Chronos (data/plots/rigorous_cache.npz),
чтобы сравнивать на одних и тех же точках.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb

from swxlib.dataset import build_kp_dataset

HORIZONS = (3, 6, 10, 24)


def main() -> None:
    z = np.load("data/plots/rigorous_cache.npz", allow_pickle=True)
    test_rows = list(z["test_rows"])
    val_rows = list(z["val_rows"])
    test_idx = np.array([r["p"] for r in test_rows], dtype=int)
    val_idx = np.array([r["p"] for r in val_rows], dtype=int)

    df = build_kp_dataset(range(2014, 2026), horizons=HORIZONS)
    feat_cols = [c for c in df.columns if not c.startswith("kp_t") and c != "kp"]
    yr = df.index.year
    train = df[yr <= 2022]

    out = {}
    for h in HORIZONS:
        m = lgb.LGBMRegressor(
            n_estimators=500, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1,
        )
        m.fit(train[feat_cols], train[f"kp_t{h}"])
        pred = m.predict(df.iloc[test_idx][feat_cols])
        out[f"lgb_h{h}"] = np.asarray(pred, dtype=np.float32)
        out[f"lgb_val_h{h}"] = np.asarray(m.predict(df.iloc[val_idx][feat_cols]), dtype=np.float32)
        print(f"h={h}: обучено, тест {len(pred)}, val {len(val_idx)}")

    np.savez("data/plots/lgb_predictions.npz", **out)
    print("сохранено data/plots/lgb_predictions.npz")


if __name__ == "__main__":
    main()
