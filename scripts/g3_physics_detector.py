"""Физический детектор сильных бурь G3+ (Kp>=7) на 48 ч вперёд.

Идея: G3+ почти всегда CME-driven, поэтому признаки — физика выбросов
и состояние магнитосферы (а не солнечный ветер L1, который "видит" 1 ч):
  cme_in24/48, cme_arr_vmax  — ожидаемые приходы и их скорость (DONKI)
  cme_ed72, cme_vmax72       — поток на Землю за 72 ч
  cme_series48               — "каннибализм": max число земных приходов
                               внутри любого 48-ч окна вперёд (из cme_in48)
  dst_now, kp_now, kp_max24  — предкондиционирование магнитосферы
  sin(год)                   — фаза сезонности (эквиноксы, эффект Рассела-Макферрона)

Метка: max Kp в (t, t+48ч] >= 7.
Обучение 2014-2022, тест 2024-25 (как у остальных оценок).
Модели: логистическая регрессия (интерпретируемые коэффициенты) и
LightGBM — сравнение. Порог по TSS на val 2023.

Метрики: событийный recall/FAR с опережением (детекция за 24-48 ч до
онсета G3+), ROC-AUC; сравнение с Chronos G3-правилом (10/24 ч).

Запуск: py -3.13 scripts/g3_physics_detector.py
Выход: data/plots/g3_detector.json + печать
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from swxlib.dataset import build_kp_dataset
from swxlib.cme_features import cme_features_at, load_cme_table
from scripts.eval_storm_tiers import event_recall_ci

H_AHEAD = 48       # горизонт метки, ч
GAP_H = 24         # слияние событий G3+, ч


def build_frame() -> tuple[pd.DataFrame, np.ndarray]:
    df = build_kp_dataset(range(2014, 2026), horizons=(24,), lags=None)
    cme = cme_features_at(df.index)
    # "каннибализм": скользящий максимум ожидаемых приходов по 48-ч окнам
    series48 = cme["cme_in48"].rolling(48, min_periods=1).max()
    X = pd.DataFrame(index=df.index)
    for c in ("cme_n72", "cme_vmax72", "cme_ed72", "cme_in24", "cme_in48", "cme_arr_vmax"):
        X[c] = cme[c]
    X["cme_series48"] = series48
    X["dst_now"] = df["dst"].fillna(0)
    X["kp_now"] = df["kp"]
    X["kp_max24"] = df["kp"].rolling(24, min_periods=1).max()
    doy = df.index.dayofyear.to_numpy(float)
    X["season_sin"] = np.sin(2 * np.pi * doy / 365.25)
    X["season_cos"] = np.cos(2 * np.pi * doy / 365.25)

    kp = df["kp"].to_numpy(float)
    # метка: max Kp в [t, t+48ч] >= 7 (скользящий максимум вперёд)
    kmax = pd.Series(kp).iloc[::-1].rolling(H_AHEAD + 1, min_periods=1).max().iloc[::-1].to_numpy()
    y = (kmax >= 7.0).astype(int)
    return X, y


def event_scores_ahead(prob_flag: np.ndarray, kp: np.ndarray, gap=GAP_H):
    """Событийный recall/FAR: событие G3+ 'поймано', если флаг стоял
    хотя бы раз в окне опережения [онсет-48ч, конец события].
    Сетка часовая -> 48 ч = 48 шагов."""
    from scripts.eval_rigorous import find_events
    true_ev = find_events(kp >= 7.0, gap)
    hits = 0
    outside = np.ones(len(kp), dtype=bool)
    for s, e in true_ev:
        lo = max(0, s - H_AHEAD)
        if prob_flag[lo:e + 1].any():
            hits += 1
        outside[lo:e + 1] = False
    misses = len(true_ev) - hits
    fa = len(find_events(prob_flag & outside, gap))
    return hits, misses, fa, len(true_ev)


def main() -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    import lightgbm as lgb

    print("строю признаки…", flush=True)
    X, y = build_frame()
    times = X.index
    year = times.year.to_numpy()
    tr = year <= 2022
    va = year == 2023
    te = year >= 2024
    print(f"train {tr.sum()}, val {va.sum()}, test {te.sum()}, "
          f"G3+-часов: train {y[tr].sum()}, test {y[te].sum()}", flush=True)

    models = {}
    lr = LogisticRegression(class_weight="balanced", max_iter=2000)
    lr.fit(X[tr], y[tr])
    models["logreg"] = lr
    gbm = lgb.LGBMClassifier(n_estimators=300, num_leaves=15, learning_rate=0.05,
                             class_weight="balanced", verbose=-1)
    gbm.fit(X[tr], y[tr])
    models["lgbm"] = gbm

    report = {}
    for name, mdl in models.items():
        p_va = mdl.predict_proba(X[va])[:, 1]
        p_te = mdl.predict_proba(X[te])[:, 1]
        # порог по TSS на val
        best_t, best_tss = 0.5, -2
        for t in np.arange(0.02, 0.98, 0.02):
            tp = ((p_va >= t) & (y[va] == 1)).sum()
            fp = ((p_va >= t) & (y[va] == 0)).sum()
            fn = ((p_va < t) & (y[va] == 1)).sum()
            tn = ((p_va < t) & (y[va] == 0)).sum()
            tss = tp / (tp + fn + 1e-9) - fp / (fp + tn + 1e-9)
            if tss > best_tss:
                best_tss, best_t = float(tss), float(t)
        flag = p_te >= best_t
        # событийная оценка: событие = связный кластер часов Kp>=7 на тесте
        kp_te = X["kp_now"][te].to_numpy()
        hits, misses, fa, n_ev = event_scores_ahead(flag, kp_te)
        rec = hits / (hits + misses) if hits + misses else float("nan")
        far = fa / (fa + hits) if fa + hits else float("nan")
        report[name] = {
            "threshold": best_t, "tss_val": best_tss,
            "roc_auc_test": float(roc_auc_score(y[te], p_te)) if y[te].any() else None,
            "events_g3_test": n_ev, "hits": hits, "misses": misses,
            "false_alarm_episodes": fa, "recall": rec, "far": far,
        }
        print(f"\n{name}: порог={best_t:.2f} (TSS val {best_tss:.2f}), "
              f"AUC test={report[name]['roc_auc_test']:.3f}")
        print(f"  события G3+: {hits}/{n_ev} обнаружены с опережением до 48 ч, "
              f"recall={rec * 100:.0f}%, ложных эпизодов FA={fa}, FAR={far * 100:.0f}%")

    # интерпретация: коэффициенты логрегрессии и важности GBM
    coef = dict(zip(X.columns, models["logreg"].coef_[0].round(3)))
    imp = dict(zip(X.columns, models["lgbm"].feature_importances_.tolist()))
    report["logreg_coef"] = coef
    report["lgbm_importance"] = imp
    print("\nкоэффициенты logreg:", json.dumps(coef, ensure_ascii=False))
    print("важности lgbm:", json.dumps(imp, ensure_ascii=False))

    with open("data/plots/g3_detector.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("\nсохранено data/plots/g3_detector.json")


if __name__ == "__main__":
    main()
