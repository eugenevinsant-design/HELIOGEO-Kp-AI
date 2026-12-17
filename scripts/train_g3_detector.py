"""Обучение и сохранение физического детектора G3+ (модель для конвейера).

Переиспользует build_frame из g3_physics_detector; сохраняет LightGBM,
порог (TSS на val 2023) и список признаков в models/g3_detector/.

Запуск: py -3.13 scripts/train_g3_detector.py
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from scripts.g3_physics_detector import build_frame

OUT = Path("models/g3_detector")


def pick_threshold(p_va: np.ndarray, y_va: np.ndarray) -> tuple[float, float]:
    best_t, best_tss = 0.5, -2.0
    for t in np.arange(0.02, 0.98, 0.02):
        tp = ((p_va >= t) & (y_va == 1)).sum()
        fp = ((p_va >= t) & (y_va == 0)).sum()
        fn = ((p_va < t) & (y_va == 1)).sum()
        tn = ((p_va < t) & (y_va == 0)).sum()
        tss = tp / (tp + fn + 1e-9) - fp / (fp + tn + 1e-9)
        if tss > best_tss:
            best_tss, best_t = float(tss), float(t)
    return best_t, best_tss


def main() -> None:
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression

    print("строю признаки…", flush=True)
    X, y = build_frame()
    year = X.index.year.to_numpy()
    tr, va = year <= 2022, year == 2023

    gbm = lgb.LGBMClassifier(n_estimators=300, num_leaves=15, learning_rate=0.05,
                             class_weight="balanced", verbose=-1)
    gbm.fit(X[tr], y[tr])
    t_gbm, tss_gbm = pick_threshold(gbm.predict_proba(X[va])[:, 1], y[va])

    lr = LogisticRegression(class_weight="balanced", max_iter=2000)
    lr.fit(X[tr], y[tr])
    t_lr, tss_lr = pick_threshold(lr.predict_proba(X[va])[:, 1], y[va])

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "lgbm.pkl").open("wb") as f:
        pickle.dump(gbm, f)
    with (OUT / "logreg.pkl").open("wb") as f:
        pickle.dump(lr, f)
    meta = {
        "threshold": t_gbm, "tss_val": tss_gbm,
        "threshold_logreg": t_lr, "tss_val_logreg": tss_lr,
        "features": list(X.columns), "horizon_h": 48,
        "train_years": "2014-2022", "val_year": 2023,
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print("сохранено:", OUT, meta)


if __name__ == "__main__":
    main()
