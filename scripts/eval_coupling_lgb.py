"""LightGBM с coupling-признаками (epsilon, newell): лаги тех же каналов.

Сравнение с базовым LightGBM на тех же тестовых точках (из rigorous_cache).
Веса редких режимов — лучшие из eval_split_robustness ((9, 20) для h=3).
Результат: data/plots/coupling_lgb.json
"""

from __future__ import annotations

import json

import numpy as np

from swxlib.dataset import build_kp_dataset
from scripts.eval_rigorous import HORIZONS, snap
from scripts.eval_split_robustness import eval_points, make_weights


def run(with_coupling: bool, weights=None):
    import lightgbm as lgb

    df = build_kp_dataset(range(2014, 2026), horizons=HORIZONS, with_coupling=with_coupling)
    feat_cols = [c for c in df.columns if not c.startswith("kp_t") and c != "kp"]
    yr = df.index.year
    train = df[yr <= 2022]

    z = np.load("data/plots/rigorous_cache.npz", allow_pickle=True)
    test_idx = np.array([r["p"] for r in z["test_rows"]], dtype=int)
    Xte = df.iloc[test_idx][feat_cols]

    out = {}
    for h in HORIZONS:
        ytr = train[f"kp_t{h}"]
        sw = make_weights(ytr.to_numpy(), *weights) if weights else None
        m = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=31,
                              subsample=0.8, colsample_bytree=0.8, random_state=42,
                              n_jobs=-1, verbose=-1)
        m.fit(train[feat_cols], ytr, sample_weight=sw)
        yt = df[f"kp_t{h}"].to_numpy()[test_idx]
        yp = snap(m.predict(Xte))
        out[h] = eval_points(yt, yp)
    return out


def fmt(tag, m):
    r7 = m['ge7_event_recall']
    r7s = f"{r7*100:.0f}%" if r7 == r7 else "—"
    f7 = m['ge7_event_far']
    f7s = f"{f7*100:.0f}%" if f7 == f7 else "—"
    print(f"  {tag:<22} ±1.5={m['acc15']:.1f}% MAE={m['mae']:.2f} | "
          f"ev5 rec={m['ge5_event_recall']*100:.0f}% FAR={m['ge5_event_far']*100:.0f}% | "
          f"ev7 rec={r7s} FAR={f7s}")


def main() -> None:
    report = {}
    print("=== LightGBM: coupling-признаки ===")
    for h in HORIZONS:
        pass
    base = run(with_coupling=False)
    cpl = run(with_coupling=True)
    cpl_w = run(with_coupling=True, weights=(9, 20))
    for h in HORIZONS:
        print(f"h={h}:")
        fmt("base", base[h])
        fmt("coupling", cpl[h])
        fmt("coupling+веса(9,20)", cpl_w[h])
    report = {"base": {str(h): base[h] for h in HORIZONS},
              "coupling": {str(h): cpl[h] for h in HORIZONS},
              "coupling_weighted": {str(h): cpl_w[h] for h in HORIZONS}}
    with open("data/plots/coupling_lgb.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("\nсохранено data/plots/coupling_lgb.json")


if __name__ == "__main__":
    main()
