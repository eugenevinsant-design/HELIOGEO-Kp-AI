"""Эмпирические формулы Kp (coupling -> Kp): физический baseline.

Проверка идеи "предсказывать бури формулами": подгоняем параметрические
формулы от солнечного ветра к Kp на 2014-2022 (scipy.optimize.curve_fit)
и меряем на тех же тестовых точках 2024-2025 (шаг 6 ч), что и Chronos.

Модели:
  newell_quad : Kp(t+h) = a + b*dPhi + c*dPhi^2          (Ньюэлл, персистентность ветра)
  newell_kp   : Kp(t+h) = a + b*dPhi + c*dPhi^2 + d*Kp(t) (+ текущий Kp)
  eps_quad    : то же с epsilon Акасофу вместо dPhi

Честность эксперимента: формула видит только ветер момента t — на горизонте h
это персистентное допущение (будущий ветер неизвестен никому).

Запуск: py -3.13 scripts/eval_formula.py
Выход: data/plots/formula_tiers.json + печать сравнения
"""
from __future__ import annotations

import json

import numpy as np
from scipy.optimize import curve_fit

from swxlib.dataset import build_kp_dataset
from swxlib.coupling import newell_coupling, akasofu_epsilon
from scripts.eval_rigorous import CONTEXT, MAX_STEPS, snap
from scripts.eval_storm_tiers import (
    STORM_KP, STRONG_KP, regression_metrics, binary_detection,
)

HORIZONS_F = (1, 3, 6, 10, 24)


def _fill(s, med=None):
    m = s.median() if med is None else med
    return s.fillna(m)


def main() -> None:
    df = build_kp_dataset(range(2014, 2026), horizons=(24,), lags=None)
    kp = df["kp"].to_numpy(float)
    bz = _fill(df["bz_gsm"], 0).to_numpy(float)
    by = _fill(df["by_gsm"] if "by_gsm" in df else df["bz_gsm"] * 0, 0).to_numpy(float)
    bt = _fill(df["bt"] if "bt" in df else df["bz_gsm"].abs(), 1).to_numpy(float)
    vsw = _fill(df["speed"]).to_numpy(float)

    dphi = newell_coupling(vsw, by, bz)
    eps = akasofu_epsilon(vsw, bt, by, bz)
    year = df.index.year

    pos_all = np.arange(len(kp))
    pos_all = pos_all[(pos_all >= CONTEXT) & (pos_all <= len(kp) - MAX_STEPS - 1)][::6]
    tr = pos_all[year[pos_all] < 2023]
    te = pos_all[year[pos_all] >= 2024]
    print(f"train точек {len(tr)}, test точек {len(te)}")

    def feats(kind, p):
        if kind == "newell_quad":
            return dphi[p], None
        if kind == "newell_kp":
            return dphi[p], kp[p]
        return eps[p], None

    def f_newell(x, a, b, c):
        return a + b * x + c * x ** 2

    def f_newell_kp(x, a, b, c, d):
        return a + b * x[0] + c * x[0] ** 2 + d * x[1]

    report = {}
    for h in HORIZONS_F:
        ytr = kp[tr + h]
        yte = kp[te + h]
        row = {}
        for kind in ("newell_quad", "newell_kp", "eps_quad"):
            x1, x2 = feats(kind, tr)
            if kind == "newell_kp":
                popt, _ = curve_fit(f_newell_kp, np.vstack([x1, x2]), ytr,
                                    p0=[1, 1e-3, 0, 0.5], maxfev=20000)
                xe1, xe2 = feats(kind, te)
                pred = f_newell_kp(np.vstack([xe1, xe2]), *popt)
            else:
                popt, _ = curve_fit(f_newell, x1, ytr, p0=[1, 1e-3, 0], maxfev=20000)
                xe1, _ = feats(kind, te)
                pred = f_newell(xe1, *popt)
            pred = snap(pred)
            m = regression_metrics(yte, pred)
            d5 = binary_detection(yte, pred, STORM_KP)
            d7 = binary_detection(yte, pred, STRONG_KP)
            row[kind] = {"coef": [float(v) for v in popt], "overall": m,
                         "ev5": d5["event"], "ev7": d7["event"]}
        report[h] = row
        print(f"\n== h={h} ==")
        print(f"{'модель':<13}{'MAE':>6}{'bias':>7}{'±0.5':>7}{'±1.0':>7}  evKp5 (FAR)   evKp7 (FAR)")
        for kind, r in row.items():
            m = r["overall"]
            e5, e7 = r["ev5"], r["ev7"]
            print(f"{kind:<13}{m['mae']:>6.2f}{m['bias']:>7.2f}{m['acc05']:>6.1f}%{m['acc10']:>6.1f}%"
                  f"  {e5['recall']*100:>4.0f}% ({e5['far']*100:>3.0f}%)"
                  f"  {e7['recall']*100:>4.0f}% ({e7['far']*100:>3.0f}%)")

    with open("data/plots/formula_tiers.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("\nсохранено data/plots/formula_tiers.json")


if __name__ == "__main__":
    main()
