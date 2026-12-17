"""Оценка по ярусам бурь: отдельный класс G3+ (Kp>=7), MAE/RMSE, узкие допуски, FAR.

Закрывает замечания ревью:
  1. Kp>=5 объединяет G1 и G5 -> метрики отдельно для Kp>=7 (класс "сильная буря");
  2. допуск +/-1.5 слишком широк для возмущённых условий -> MAE/RMSE + допуски
     +/-1.0 и +/-0.5, стратифицированные по режимам;
  4. event-recall без ложных детекций -> event-precision и FAR для Kp>=5 и Kp>=7.

Все пороги/правила подбираются на val 2023, замеры — на тесте 2024-2025.
Предсказания Chronos берутся из кэша (data/plots/rigorous_cache.npz),
LightGBM — из data/plots/lgb_predictions.npz (те же точки).

Результат: data/plots/storm_tiers.json + data/plots/storm_tiers.png
"""

from __future__ import annotations

import itertools
import json

import numpy as np

from scripts.eval_rigorous import (
    HORIZONS, TOLERANCE, EVENT_GAP_HOURS, snap, to_class, hss_tss,
    find_events, predict_with_params, predict_median, true_values,
)

STRONG_KP = 7.0
STORM_KP = 5.0

# Ярусы: тишина / активность / умеренная буря (G1-G2) / сильная буря (G3-G5)
TIER_NAMES = ["тишина", "активность", "G1-G2", "G3+"]


def to_tier(kp):
    kp = np.asarray(kp, dtype=float)
    out = np.zeros_like(kp, dtype=int)
    out[(kp >= 4) & (kp < 5)] = 1
    out[(kp >= 5) & (kp < 7)] = 2
    out[kp >= 7] = 3
    return out


def event_scores_thr(y_true_kp, y_pred_kp, thr, gap=EVENT_GAP_HOURS):
    """Event-based (hits, misses, false_alarms) для порога thr."""
    true_ev = find_events(np.asarray(y_true_kp) >= thr, gap)
    pred_ev = find_events(np.asarray(y_pred_kp) >= thr, gap)
    hits, used = 0, set()
    for ts, te in true_ev:
        for pi, (ps, pe) in enumerate(pred_ev):
            if pi in used:
                continue
            if ps < te and ts < pe:
                used.add(pi)
                hits += 1
                break
    return hits, len(true_ev) - hits, len(pred_ev) - len(used), len(true_ev), len(pred_ev)


def event_recall_ci(y_true_kp, y_pred_kp, thr, n_boot=2000, seed=42, gap=EVENT_GAP_HOURS):
    """Бутстрап-CI event-recall: перевыборка СОБЫТИЙ, а не часов."""
    rng = np.random.default_rng(seed)
    true_ev = find_events(np.asarray(y_true_kp) >= thr, gap)
    pred_ev = find_events(np.asarray(y_pred_kp) >= thr, gap)
    if not true_ev:
        return float("nan"), float("nan")
    hit_flags = []
    for ts, te in true_ev:
        hit_flags.append(any(ps < te and ts < pe for ps, pe in pred_ev))
    hit_flags = np.array(hit_flags, dtype=float)
    n = len(hit_flags)
    vals = [hit_flags[rng.integers(0, n, n)].mean() for _ in range(n_boot)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def regression_metrics(yt, yp):
    err = yp - yt
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "bias": float(err.mean()),
        "acc05": float((np.abs(err) <= 0.5).mean() * 100),
        "acc10": float((np.abs(err) <= 1.0).mean() * 100),
        "acc15": float((np.abs(err) <= TOLERANCE).mean() * 100),
    }


def per_class_prf(yt_cls, yp_cls, n_classes=4):
    rows = []
    for c in range(n_classes):
        tp = int(((yt_cls == c) & (yp_cls == c)).sum())
        fp = int(((yt_cls != c) & (yp_cls == c)).sum())
        fn = int(((yt_cls == c) & (yp_cls != c)).sum())
        n = int((yt_cls == c).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        rows.append({"class": TIER_NAMES[c], "precision": p, "recall": r, "f1": f1, "n": n})
    return rows


def binary_detection(yt, yp, thr):
    yt_b = np.asarray(yt) >= thr
    yp_b = np.asarray(yp) >= thr
    tp = int((yt_b & yp_b).sum())
    fp = int((~yt_b & yp_b).sum())
    fn = int((yt_b & ~yp_b).sum())
    hss, tss = hss_tss(yt_b, yp_b)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    hits, miss, fa, n_ev_t, n_ev_p = event_scores_thr(yt, yp, thr)
    ev_rec = hits / (hits + miss) if hits + miss else float("nan")
    ev_prec = hits / (hits + fa) if hits + fa else float("nan")
    far = fa / (fa + hits) if fa + hits else float("nan")
    lo, hi = event_recall_ci(yt, yp, thr)
    return {
        "point": {"precision": prec, "recall": rec, "f1": f1, "hss": hss, "tss": tss,
                  "tp": tp, "fp": fp, "fn": fn},
        "event": {"hits": hits, "misses": miss, "false_alarms": fa,
                  "n_true_events": n_ev_t, "n_pred_events": n_ev_p,
                  "recall": ev_rec, "precision": ev_prec, "far": far,
                  "recall_ci95": [lo, hi]},
    }


def fit_params_on_val(val_rows, val_kp):
    """Тот же grid по порогам hybrid на val 2023 (TSS), что и в eval_rigorous."""
    grid = {
        "t_bz_mod": [-3, -5], "t_bz_str": [-8, -10], "t_bz_ext": [-15, -20],
        "t_vsw_mod": [550, 600], "t_vsw_str": [650, 700], "t_vsw_ext": [750, 800],
        "t_dvsw_mod": [40, 50], "t_dvsw_str": [80, 100],
    }
    best = None
    for combo in itertools.product(*grid.values()):
        params = {"thresholds": combo, "decay": {3: 1.0, 6: 0.9, 10: 0.75, 24: 0.5}}
        scores = []
        for h in HORIZONS:
            yt = true_values(val_rows, val_kp, h)
            yp = snap(predict_with_params(val_rows, params, h))
            _, tss = hss_tss(yt >= STORM_KP, yp >= STORM_KP)
            if not np.isnan(tss):
                scores.append(tss)
        m = float(np.mean(scores)) if scores else -999
        if best is None or m > best[0]:
            best = (m, params)
    return best[1]


def p_ge(rows, h, thr):
    """Вероятность Kp >= thr по 21 квантилю (доля квантилей выше порога)."""
    return np.array([float((np.asarray(r["q"])[:, h - 1] >= thr).mean()) for r in rows])


def fit_strong_rule(val_rows, val_kp):
    """Правило детекции G3+ (Kp>=7): P(kp>=7) >= theta; theta по TSS на val.

    Кандидаты: порог по вероятности из квантилей на каждом горизонте.
    Возвращает {h: theta}.
    """
    thetas = {}
    for h in HORIZONS:
        yt = true_values(val_rows, val_kp, h) >= STRONG_KP
        p7 = p_ge(val_rows, h, STRONG_KP)
        best_t, best_tss = 0.5, -2.0
        for t in np.arange(0.05, 0.96, 0.05):
            _, tss = hss_tss(yt, p7 >= t)
            if not np.isnan(tss) and tss > best_tss:
                best_tss, best_t = tss, float(t)
        thetas[h] = best_t
    return thetas


def main() -> None:
    z = np.load("data/plots/rigorous_cache.npz", allow_pickle=True)
    val_rows, val_kp = list(z["val_rows"]), z["val_kp"]
    test_rows, test_kp = list(z["test_rows"]), z["test_kp"]
    lz = np.load("data/plots/lgb_predictions.npz")

    params = fit_params_on_val(val_rows, val_kp)
    print(f"пороги hybrid из val: {params['thresholds']}")
    strong_thetas = fit_strong_rule(val_rows, val_kp)
    print(f"пороги P(kp>=7) из val: {strong_thetas}")

    # веса ансамбля (как в ensemble.py) — на val
    weights = {}
    for h in HORIZONS:
        vt = true_values(val_rows, val_kp, h)
        vc = snap(predict_with_params(val_rows, params, h))
        vl = snap(lz[f"lgb_val_h{h}"])
        best_w, best_acc = 0.0, -1.0
        for w in np.arange(0, 1.01, 0.1):
            acc = (np.abs(snap(w * vc + (1 - w) * vl) - vt) <= TOLERANCE).mean()
            if acc > best_acc:
                best_acc, best_w = acc, float(w)
        weights[h] = best_w

    report = {"params": {"hybrid_thresholds": list(params["thresholds"]),
                          "strong_thetas": {str(k): v for k, v in strong_thetas.items()},
                          "ensemble_weights": {str(k): v for k, v in weights.items()}},
              "horizons": {}}

    for h in HORIZONS:
        yt = true_values(test_rows, test_kp, h)
        preds = {
            "chronos_hybrid": snap(predict_with_params(test_rows, params, h)),
            "chronos_median": snap(predict_median(test_rows, h)),
            "lightgbm": snap(lz[f"lgb_h{h}"]),
        }
        preds["ensemble"] = snap(weights[h] * preds["chronos_hybrid"]
                                 + (1 - weights[h]) * preds["lightgbm"])
        # детектор G3+ по вероятности (порог из val)
        strong_flag = p_ge(test_rows, h, STRONG_KP) >= strong_thetas[h]

        yt_tier = to_tier(yt)
        hrep = {}
        for name, yp in preds.items():
            entry = {"overall": regression_metrics(yt, yp)}
            # стратификация по ярусам ИСТИННОГО Kp
            by_tier = {}
            for c, tname in enumerate(TIER_NAMES):
                m = yt_tier == c
                if m.sum() >= 5:
                    by_tier[tname] = {"n": int(m.sum()), **regression_metrics(yt[m], yp[m])}
            entry["by_tier"] = by_tier
            entry["class4"] = per_class_prf(yt_tier, to_tier(yp))
            entry["storm_ge5"] = binary_detection(yt, yp, STORM_KP)
            entry["storm_ge7"] = binary_detection(yt, yp, STRONG_KP)
            hrep[name] = entry

        # детектор G3+ по вероятности — как бинарный классификатор
        hrep["g3_rule_proba"] = {
            "theta": strong_thetas[h],
            "storm_ge7": binary_detection(yt, np.where(strong_flag, 7.0, 0.0), STRONG_KP),
        }
        report["horizons"][str(h)] = hrep

        # --- печать сводки ---
        print(f"\n===== h={h} ч =====")
        print(f"{'модель':<16}{'MAE':>6}{'RMSE':>7}{'bias':>7}{'±0.5':>7}{'±1.0':>7}{'±1.5':>7}")
        for name, yp in preds.items():
            m = hrep[name]["overall"]
            print(f"{name:<16}{m['mae']:>6.2f}{m['rmse']:>7.2f}{m['bias']:>7.2f}"
                  f"{m['acc05']:>6.1f}%{m['acc10']:>6.1f}%{m['acc15']:>6.1f}%")
        hyb = hrep["chronos_hybrid"]
        print("  hybrid по ярусам истинного Kp:")
        for tname in TIER_NAMES:
            if tname in hyb["by_tier"]:
                t = hyb["by_tier"][tname]
                print(f"    {tname:<11} n={t['n']:<5} MAE={t['mae']:.2f} RMSE={t['rmse']:.2f}"
                      f" bias={t['bias']:+.2f} ±1.0={t['acc10']:.1f}% ±1.5={t['acc15']:.1f}%")
        for thr, key in ((STORM_KP, "storm_ge5"), (STRONG_KP, "storm_ge7")):
            d = hyb[key]
            e = d["event"]
            print(f"  hybrid Kp>={thr:g}: point P={d['point']['precision']:.2f} R={d['point']['recall']:.2f}"
                  f" HSS={d['point']['hss']:.3f} | события: {e['hits']}/{e['n_true_events']} поймано,"
                  f" FA={e['false_alarms']}, recall={e['recall']*100:.1f}%"
                  f" (CI {e['recall_ci95'][0]*100:.0f}-{e['recall_ci95'][1]*100:.0f}%),"
                  f" precision={e['precision']*100:.1f}%, FAR={e['far']*100:.1f}%")
        g3 = hrep["g3_rule_proba"]["storm_ge7"]
        e = g3["event"]
        print(f"  G3-правило (P>={strong_thetas[h]:.2f}): point P={g3['point']['precision']:.2f}"
              f" R={g3['point']['recall']:.2f} | события: {e['hits']}/{e['n_true_events']},"
              f" FA={e['false_alarms']}, recall={e['recall']*100:.1f}%, FAR={e['far']*100:.1f}%")

    with open("data/plots/storm_tiers.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("\nсохранено data/plots/storm_tiers.json")


if __name__ == "__main__":
    main()
