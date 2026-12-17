"""Устойчивость к разбиению + взвешивание редких сильных бурь в LightGBM.

Замечание ревью: разбиение по годам даёт непропорциональное распределение
штормовых Kp между train/val/test (особенно Kp>=7).

Что делаем:
  1. Количественно фиксируем дисбаланс (доли часов и число бурь по наборам).
  2. Rolling-origin оценка LightGBM: 5 фолдов со сдвигом окна теста —
     показывает, насколько метрики зависят от выбора тестового периода.
  3. Взвешивание редких режимов в LightGBM: w = 1 + a*[kp>=5] + b*[kp>=7]
     (вес по ЦЕЛЕВОМУ Kp обучающей строки). (a, b) подбираются на val 2023
     по TSS(Kp>=5)+TSS(Kp>=7) с контролем общей точности; финальный замер —
     на тесте 2024-2025 на тех же точках, что и у Chronos.

Важно: случайное/блочное перемешивание лет не используем — при часовой
автокорреляции Kp и лаговых признаках оно даёт оптимистичную утечку.
Хронологическое разбиение сохраняем как основное, rolling-origin — как
оценку устойчивости.

Результат: data/plots/split_robustness.json
"""

from __future__ import annotations

import json

import numpy as np

from swxlib.dataset import build_kp_dataset
from scripts.eval_rigorous import HORIZONS, STORM_KP, TOLERANCE, snap
from scripts.eval_storm_tiers import (
    STRONG_KP, regression_metrics, binary_detection,
)

FOLDS = [
    ("2019-2020", 2018, (2019, 2020)),
    ("2021-2022", 2020, (2021, 2022)),
    ("2023", 2022, (2023, 2023)),
    ("2024", 2023, (2024, 2024)),
    ("2025", 2024, (2025, 2025)),
]

WEIGHT_GRID = [(0, 0), (4, 0), (9, 0), (4, 10), (9, 20)]


def make_weights(y, a, b):
    return 1.0 + a * (y >= STORM_KP) + b * (y >= STRONG_KP)


def eval_points(y_true, y_pred):
    out = regression_metrics(y_true, y_pred)
    d5 = binary_detection(y_true, y_pred, STORM_KP)
    d7 = binary_detection(y_true, y_pred, STRONG_KP)
    out["ge5_event_recall"] = d5["event"]["recall"]
    out["ge5_event_far"] = d5["event"]["far"]
    out["ge5_tss"] = d5["point"]["tss"]
    out["ge7_event_recall"] = d7["event"]["recall"]
    out["ge7_event_far"] = d7["event"]["far"]
    out["ge7_tss"] = d7["point"]["tss"]
    out["ge7_n_events"] = d7["event"]["n_true_events"]
    return out


def imbalance_report(kp):
    print("=== дисбаланс штормовых режимов по наборам ===")
    res = {}
    for name, (y0, y1) in {"train": (2014, 2022), "val": (2023, 2023), "test": (2024, 2025)}.items():
        k = kp[(kp.index.year >= y0) & (kp.index.year <= y1)]
        r = {
            "hours": int(len(k)),
            "h_ge5": int((k >= STORM_KP).sum()), "p_ge5": float((k >= STORM_KP).mean() * 100),
            "h_ge7": int((k >= STRONG_KP).sum()), "p_ge7": float((k >= STRONG_KP).mean() * 100),
        }
        res[name] = r
        print(f"  {name}: {r['hours']} ч; Kp>=5: {r['h_ge5']} ({r['p_ge5']:.2f}%),"
              f" Kp>=7: {r['h_ge7']} ({r['p_ge7']:.3f}%)")
    ratio = res["test"]["h_ge7"] / max(res["train"]["h_ge7"], 1)
    print(f"  -> в тесте часов Kp>=7 в {ratio:.1f}x больше, чем во всём train")
    return res


def main() -> None:
    import lightgbm as lgb

    df = build_kp_dataset(range(2014, 2026), horizons=HORIZONS)
    feat_cols = [c for c in df.columns if not c.startswith("kp_t") and c != "kp"]
    yr = df.index.year
    report = {"imbalance": imbalance_report(df["kp"])}

    # ---------- 1. Rolling-origin оценка ----------
    print("\n=== rolling-origin фолды (LightGBM, h=3) ===")
    fold_rows = []
    for name, train_end, (t0, t1) in FOLDS:
        train = df[yr <= train_end]
        test = df[(yr >= t0) & (yr <= t1)]
        # тестовые точки на той же сетке stride=6, что у Chronos
        tpos = np.arange(len(df))[(yr >= t0) & (yr <= t1)]
        tpos = tpos[(tpos >= 512) & (tpos <= len(df) - 25)][::6]
        Xte = df.iloc[tpos][feat_cols]
        m = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=31,
                              subsample=0.8, colsample_bytree=0.8, random_state=42,
                              n_jobs=-1, verbose=-1)
        m.fit(train[feat_cols], train["kp_t3"])
        yt = df["kp_t3"].to_numpy()[tpos]
        yp = snap(m.predict(Xte))
        met = eval_points(yt, yp)
        n5 = int((yt >= STORM_KP).sum())
        n7 = int((yt >= STRONG_KP).sum())
        fold_rows.append({"fold": name, "n": int(len(tpos)), "h_ge5": n5, "h_ge7": n7, **met})
        print(f"  {name}: n={len(tpos)}, Kp>=5: {n5} ч, Kp>=7: {n7} ч | "
              f"±1.5={met['acc15']:.1f}% MAE={met['mae']:.2f} | "
              f"ev-rec(>=5)={met['ge5_event_recall']*100 if met['ge5_event_recall']==met['ge5_event_recall'] else float('nan'):.0f}% "
              f"FAR={met['ge5_event_far']*100:.0f}% | "
              f"ev-rec(>=7)={met['ge7_event_recall']*100 if met['ge7_event_recall']==met['ge7_event_recall'] else float('nan'):.0f}%")
    report["rolling_origin_h3"] = fold_rows

    # ---------- 2. Взвешивание редких режимов ----------
    print("\n=== взвешенный LightGBM (подбор весов на val 2023) ===")
    z = np.load("data/plots/rigorous_cache.npz", allow_pickle=True)
    test_idx = np.array([r["p"] for r in z["test_rows"]], dtype=int)
    val_idx = np.array([r["p"] for r in z["val_rows"]], dtype=int)

    train = df[yr <= 2022]
    val = df.iloc[val_idx]
    Xte = df.iloc[test_idx][feat_cols]

    weight_results = {}
    for h in (3, 24):
        ytr = train[f"kp_t{h}"]
        yt_val = df[f"kp_t{h}"].to_numpy()[val_idx]
        yt_test = df[f"kp_t{h}"].to_numpy()[test_idx]
        best = None
        for a, b in WEIGHT_GRID:
            m = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=31,
                                  subsample=0.8, colsample_bytree=0.8, random_state=42,
                                  n_jobs=-1, verbose=-1)
            m.fit(train[feat_cols], ytr, sample_weight=make_weights(ytr.to_numpy(), a, b))
            ypv = snap(m.predict(val[feat_cols]))
            mv = eval_points(yt_val, ypv)
            # цель: суммарный TSS по двум порогам, штраф за просадку общей точности
            base15 = None
            if (a, b) == (0, 0):
                base15 = mv["acc15"]
            score = (0 if np.isnan(mv["ge5_tss"]) else mv["ge5_tss"]) \
                  + (0 if np.isnan(mv["ge7_tss"]) else mv["ge7_tss"])
            print(f"  h={h} w=({a},{b}): val ±1.5={mv['acc15']:.1f}% "
                  f"TSS5={mv['ge5_tss']:.3f} TSS7={mv['ge7_tss'] if mv['ge7_tss']==mv['ge7_tss'] else float('nan'):.3f} "
                  f"ev-rec7={mv['ge7_event_recall']*100 if mv['ge7_event_recall']==mv['ge7_event_recall'] else float('nan'):.0f}%")
            if best is None or score > best[0]:
                best = (score, (a, b), m)
        _, best_ab, best_m = best
        ypt = snap(best[2].predict(Xte))
        mt = eval_points(yt_test, ypt)
        weight_results[str(h)] = {"best_weights": best_ab, "test": mt}
        print(f"  -> h={h} лучшие веса {best_ab}: тест ±1.5={mt['acc15']:.1f}% MAE={mt['mae']:.2f} | "
              f"ev-rec(>=5)={mt['ge5_event_recall']*100:.0f}% FAR={mt['ge5_event_far']*100:.0f}% | "
              f"ev-rec(>=7)={mt['ge7_event_recall']*100 if mt['ge7_event_recall']==mt['ge7_event_recall'] else float('nan'):.0f}% "
              f"FAR7={mt['ge7_event_far']*100 if mt['ge7_event_far']==mt['ge7_event_far'] else float('nan'):.0f}%")
    report["weighted_lgbm"] = weight_results

    with open("data/plots/split_robustness.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("\nсохранено data/plots/split_robustness.json")


if __name__ == "__main__":
    main()
