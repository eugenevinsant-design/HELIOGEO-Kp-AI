"""Строгая оценка: переподбор порогов на val 2023, честный замер на тесте.

Закрывает замечания ревью:
  1. пороги hybrid подбираются на val 2023 (не на тесте);
  2. статистическая значимость (бутстрап-CI, McNemar);
  3. доменные метрики: HSS, TSS, event-based recall/precision;
  7. Brier score по классам.

Определение события-бури: Kp >= 5, соседние эпизоды склеиваются,
если разрыв между ними <= 6 часов.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from swxlib.dataset import build_kp_dataset

HORIZONS = (3, 6, 10, 24)
CONTEXT = 512
MAX_STEPS = 24
STORM_KP = 5.0
EVENT_GAP_HOURS = 6
TOLERANCE = 1.5


def snap(kp):
    return np.clip(np.round(np.asarray(kp) * 3) / 3, 0.0, 9.0)


def to_class(kp):
    kp = np.asarray(kp)
    out = np.zeros_like(kp, dtype=int)
    out[(kp >= 4) & (kp < 5)] = 1
    out[kp >= 5] = 2
    return out


def hss_tss(y_true_bin: np.ndarray, y_pred_bin: np.ndarray) -> tuple[float, float]:
    """Heidke Skill Score и Peirce Skill Score (TSS) для бинарной задачи."""
    yt = y_true_bin.astype(bool)
    yp = y_pred_bin.astype(bool)
    n = len(yt)
    hits = int((yt & yp).sum())
    misses = int((yt & ~yp).sum())
    fa = int((~yt & yp).sum())
    cn = int((~yt & ~yp).sum())
    # Каноническая формула HSS для 2x2:
    # HSS = 2*(TP*TN - FP*FN) / ((TP+FN)*(FN+TN) + (TP+FP)*(FP+TN))
    tp, fn_, fp_, tn = hits, misses, fa, cn
    num = 2 * (tp * tn - fp_ * fn_)
    den = (tp + fn_) * (fn_ + tn) + (tp + fp_) * (fp_ + tn)
    hss = num / den if den else float("nan")
    # TSS = recall + specificity - 1 = (hits/(hits+misses)) - (fa/(fa+cn))
    tpr = hits / (hits + misses) if (hits + misses) else float("nan")
    fpr = fa / (fa + cn) if (fa + cn) else float("nan")
    tss = tpr - fpr if not (np.isnan(tpr) or np.isnan(fpr)) else float("nan")
    return hss, tss


def brier_multiclass(y_true_cls: np.ndarray, proba: np.ndarray) -> float:
    """Brier score для мультикласса: mean sum_k (p_k - y_k)^2."""
    n = len(y_true_cls)
    onehot = np.zeros_like(proba)
    onehot[np.arange(n), y_true_cls] = 1.0
    return float(((proba - onehot) ** 2).sum(axis=1).mean())


def find_events(mask: np.ndarray, gap: int = EVENT_GAP_HOURS) -> list[tuple[int, int]]:
    """Найти события: индексы [start, end) где mask=True, склейка разрывов <= gap."""
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return []
    events = []
    start = idx[0]
    prev = idx[0]
    for i in idx[1:]:
        if i - prev <= gap:
            prev = i
        else:
            events.append((start, prev + 1))
            start = i
            prev = i
    events.append((start, prev + 1))
    return events


def event_scores(y_true_kp: np.ndarray, y_pred_kp: np.ndarray, gap: int = EVENT_GAP_HOURS) -> tuple[int, int, int]:
    """Event-based: сколько бурь поймано (pred-event пересекает true-event).

    Возвращает (hits, misses, false_alarms) на уровне событий.
    """
    true_ev = find_events(y_true_kp >= STORM_KP, gap)
    pred_ev = find_events(y_pred_kp >= STORM_KP, gap)
    hits = 0
    used_pred = set()
    for ts, te in true_ev:
        matched = False
        for pi, (ps, pe) in enumerate(pred_ev):
            if pi in used_pred:
                continue
            # пересечение интервалов
            if ps < te and ts < pe:
                used_pred.add(pi)
                matched = True
                break
        if matched:
            hits += 1
    misses = len(true_ev) - hits
    fa = len(pred_ev) - len(used_pred)
    return hits, misses, fa


def load_and_predict() -> dict:
    """Прогнать Chronos-2 на val (2023) и test (2024-2025), вернуть распределения."""
    import torch
    from chronos import Chronos2Pipeline

    df = build_kp_dataset(range(2014, 2026), horizons=(24,), lags=None)
    kp = df["kp"].to_numpy(dtype=np.float32)
    bz_s = df["bz_gsm"].fillna(0)
    vsw_s = df["speed"].fillna(df["speed"].median())
    den_s = df["density"].fillna(df["density"].median())
    bz = bz_s.to_numpy(dtype=np.float32)
    vsw = vsw_s.to_numpy(dtype=np.float32)
    den = den_s.to_numpy(dtype=np.float32)
    dst_s = df["dst"].fillna(0)
    dst = dst_s.to_numpy(dtype=np.float32)
    bz_roll3 = bz_s.rolling(3, min_periods=1).mean().to_numpy(dtype=np.float32)
    dvsw = vsw_s.diff().fillna(0).clip(-100, 100).to_numpy(dtype=np.float32)
    year = df.index.year

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=device, dtype=torch.float32)

    out = {}
    for split, mask in (("val", year == 2023), ("test", year >= 2024)):
        pos = np.where(mask)[0]
        pos = pos[pos >= CONTEXT]
        pos = pos[pos <= len(kp) - MAX_STEPS - 1]
        pos = pos[::6]
        rows = []
        batch = 32
        for i in range(0, len(pos), batch):
            chunk = pos[i:i + batch]
            inputs = [{
                "target": torch.tensor(kp[p - CONTEXT:p], dtype=torch.float32),
                "past_covariates": {
                    "bz": torch.tensor(bz[p - CONTEXT:p], dtype=torch.float32),
                    "vsw": torch.tensor(vsw[p - CONTEXT:p], dtype=torch.float32),
                    "density": torch.tensor(den[p - CONTEXT:p], dtype=torch.float32),
                    "dst": torch.tensor(dst[p - CONTEXT:p], dtype=torch.float32),
                    "bz_roll3": torch.tensor(bz_roll3[p - CONTEXT:p], dtype=torch.float32),
                    "dvsw": torch.tensor(dvsw[p - CONTEXT:p], dtype=torch.float32),
                },
            } for p in chunk]
            pred = pipe.predict(inputs, prediction_length=MAX_STEPS)
            for j, p in enumerate(chunk):
                q = pred[j].cpu().numpy() if isinstance(pred[j], torch.Tensor) else np.asarray(pred[j])
                if q.ndim == 3:
                    q = q[0]
                rows.append({
                    "p": p,
                    "bz": float(bz[p - 1]),
                    "vsw": float(vsw[p - 1]),
                    "dvsw": float(dvsw[p - 1]),
                    "dst": float(dst[p - 1]),
                    "bz_trend": float(bz[p - 1] - bz[p - 4]) if p >= 4 else 0.0,
                    "q": q,
                })
        out[split] = {"rows": rows, "kp": kp}
        print(f"{split}: {len(rows)} точек")
    return out


def q_index_from_params(bz, vsw, dvsw, bz_trend, h, params):
    """Индекс квантиля по параметрам (пороги + затухание)."""
    t_bz_mod, t_bz_str, t_bz_ext, t_vsw_mod, t_vsw_str, t_vsw_ext, t_dvsw_mod, t_dvsw_str = params["thresholds"]
    decay = params["decay"].get(h, 0.5)
    if bz < t_bz_ext or vsw > t_vsw_ext:
        base = 18
    elif bz < t_bz_str or vsw > t_vsw_str or dvsw > t_dvsw_str:
        base = 18
    elif bz < t_bz_mod or vsw > t_vsw_mod or dvsw > t_dvsw_mod:
        base = 16
    else:
        base = 10
    if base > 10 and bz_trend > 0:
        decay *= 0.8
    qi = round(10 + (base - 10) * decay)
    return max(10, min(20, qi))


def predict_with_params(rows, params, h):
    """Вернуть Kp-прогноз по выбранному квантилю для горизонта h."""
    return np.array([
        float(r["q"][q_index_from_params(r["bz"], r["vsw"], r["dvsw"], r["bz_trend"], h, params), h - 1])
        for r in rows
    ])


def predict_median(rows, h):
    return np.array([float(r["q"][10, h - 1]) for r in rows])


def true_values(rows, kp, h):
    return np.array([float(kp[r["p"] + h]) for r in rows])


def bootstrap_ci(y_true, y_pred, metric_fn, n_boot=1000, seed=42):
    """Бутстрап-доверительный интервал (95%) для метрики."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(metric_fn(y_true[idx], y_pred[idx]))
    vals = np.array(vals)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def mcnemar(y_true, pred_a, pred_b):
    """McNemar: сравнить две модели по правильности предсказания класса."""
    from scipy.stats import binomtest
    a_ok = (to_class(snap(pred_a)) == to_class(y_true))
    b_ok = (to_class(snap(pred_b)) == to_class(y_true))
    b01 = int((a_ok & ~b_ok).sum())
    b10 = int((~a_ok & b_ok).sum())
    if b01 + b10 == 0:
        return b01, b10, 1.0
    res = binomtest(b01, b01 + b10, 0.5)
    return b01, b10, float(res.pvalue)


def apply_temperature(proba: np.ndarray, t: float) -> np.ndarray:
    """Смягчить/усилить вероятности степенью 1/t и нормировать."""
    p = np.clip(proba, 1e-6, 1.0) ** (1.0 / t)
    return p / p.sum(axis=1, keepdims=True)


def fit_temperature(proba: np.ndarray, y_cls: np.ndarray) -> float:
    """Подобрать T на val по минимальному log-loss."""
    from sklearn.metrics import log_loss
    best_t, best_ll = 1.0, float("inf")
    for t in np.arange(0.5, 3.01, 0.1):
        p = apply_temperature(proba, t)
        try:
            ll = log_loss(y_cls, p, labels=[0, 1, 2])
        except ValueError:
            continue
        if ll < best_ll:
            best_ll, best_t = ll, float(t)
    return best_t


def reliability_table(proba: np.ndarray, y_cls: np.ndarray, n_bins: int = 10):
    """Надёжность: для предсказанной вероятности класса storm — фактическая частота."""
    p_storm = proba[:, 2]
    y_storm = (y_cls == 2).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    rows = []
    for i in range(n_bins):
        m = (p_storm >= bins[i]) & (p_storm < bins[i + 1])
        if m.sum() > 0:
            rows.append((float(p_storm[m].mean()), float(y_storm[m].mean()), int(m.sum())))
    return rows


def main() -> None:
    import os
    cache = "data/plots/rigorous_cache.npz"
    if os.path.exists(cache):
        print("=== загрузка предсказаний из кэша ===")
        z = np.load(cache, allow_pickle=True)
        data = {
            "val": {"rows": list(z["val_rows"]), "kp": z["val_kp"]},
            "test": {"rows": list(z["test_rows"]), "kp": z["test_kp"]},
        }
    else:
        print("=== загрузка предсказаний ===")
        data = load_and_predict()
        np.savez(
            cache,
            val_rows=np.array(data["val"]["rows"], dtype=object),
            val_kp=data["val"]["kp"],
            test_rows=np.array(data["test"]["rows"], dtype=object),
            test_kp=data["test"]["kp"],
        )
        print(f"кэш сохранён: {cache}")
    val_rows = data["val"]["rows"]
    val_kp = data["val"]["kp"]
    test_rows = data["test"]["rows"]
    test_kp = data["test"]["kp"]

    # --- Grid по порогам на val (метрика: HSS по h=3 и среднее по горизонтам) ---
    print("\n=== подбор порогов на val 2023 (метрика TSS) ===")
    grid = {
        "t_bz_mod": [-3, -5], "t_bz_str": [-8, -10], "t_bz_ext": [-15, -20],
        "t_vsw_mod": [550, 600], "t_vsw_str": [650, 700], "t_vsw_ext": [750, 800],
        "t_dvsw_mod": [40, 50], "t_dvsw_str": [80, 100],
    }
    best = None
    for combo in itertools.product(*grid.values()):
        params = {
            "thresholds": combo,
            "decay": {3: 1.0, 6: 0.9, 10: 0.75, 24: 0.5},
        }
        scores = []
        for h in HORIZONS:
            yt = true_values(val_rows, val_kp, h)
            yp = snap(predict_with_params(val_rows, params, h))
            _, tss = hss_tss(yt >= STORM_KP, yp >= STORM_KP)
            if not np.isnan(tss):
                scores.append(tss)
        mean_tss = float(np.mean(scores)) if scores else -999
        if best is None or mean_tss > best[0]:
            best = (mean_tss, params, combo)
    print(f"лучший mean-TSS на val: {best[0]:.4f}")
    print(f"пороги: {best[2]}")
    best_params = best[1]

    # --- Калибровка: температура по val (log-loss), затем на тест ---
    print("\n=== калибровка (temperature scaling) ===")
    temps = {}
    for h in HORIZONS:
        val_proba = np.array([[ (to_class(r["q"][:, h-1]) == c).mean() for c in range(3)] for r in val_rows])
        val_true = to_class(true_values(val_rows, val_kp, h))
        t = fit_temperature(val_proba, val_true)
        temps[h] = t
        print(f"  h={h}: T={t:.1f}")

    # Индексы и годы теста (для McNemar vs LightGBM и по годам)
    df_lgb = build_kp_dataset(range(2014, 2026), horizons=HORIZONS)
    test_idx = [r["p"] for r in test_rows]
    years_test = np.array([df_lgb.index[p].year for p in test_idx])

    # --- Финальный замер на тесте ---
    print("\n=== финальный замер на тесте (пороги из val) ===")
    for h in HORIZONS:
        yt = true_values(test_rows, test_kp, h)
        yp_hyb = snap(predict_with_params(test_rows, best_params, h))
        yp_med = snap(predict_median(test_rows, h))

        acc = (np.abs(yp_hyb - yt) <= TOLERANCE).mean() * 100
        acc_med = (np.abs(yp_med - yt) <= TOLERANCE).mean() * 100
        hss, tss = hss_tss(yt >= STORM_KP, yp_hyb >= STORM_KP)
        hits, miss, fa = event_scores(yt, yp_hyb)
        recall_ev = hits / (hits + miss) * 100 if (hits + miss) else float("nan")
        prec_ev = hits / (hits + fa) * 100 if (hits + fa) else float("nan")

        # вероятности классов и Brier: до и после калибровки
        proba = np.array([[ (to_class(r["q"][:, h-1]) == c).mean() for c in range(3)] for r in test_rows])
        y_cls = to_class(yt)
        brier = brier_multiclass(y_cls, proba)
        proba_cal = apply_temperature(proba, temps[h])
        brier_cal = brier_multiclass(y_cls, proba_cal)

        # бутстрап-CI для accuracy
        lo, hi = bootstrap_ci(yt, yp_hyb, lambda a, b: (np.abs(b - a) <= TOLERANCE).mean() * 100)
        # McNemar hybrid vs median
        b01, b10, pval = mcnemar(yt, yp_hyb, yp_med)

        # McNemar hybrid vs LightGBM (предсказания из отдельного процесса)
        import os as _os
        if _os.path.exists("data/plots/lgb_predictions.npz"):
            lz = np.load("data/plots/lgb_predictions.npz")
            lgb_pred = snap(lz[f"lgb_h{h}"])
            lb01, lb10, lpval = mcnemar(yt, yp_hyb, lgb_pred)
            lgb_ok = (np.abs(lgb_pred - yt) <= TOLERANCE).mean() * 100
        else:
            lb01 = lb10 = 0
            lpval = float("nan")
            lgb_ok = float("nan")

        # бутстрап по годам внутри теста
        per_year = []
        for yv in np.unique(years_test):
            msk = years_test == yv
            if msk.sum() > 10:
                per_year.append((np.abs(yp_hyb[msk] - yt[msk]) <= TOLERANCE).mean() * 100)
        year_str = " ".join(f"{v:.1f}" for v in per_year)

        print(f"\nh={h}:")
        print(f"  accuracy +/-1.5: hybrid={acc:.1f}% (CI {lo:.1f}-{hi:.1f})  median={acc_med:.1f}%")
        print(f"  HSS={hss:.3f}  TSS={tss:.3f}  Brier={brier:.3f} -> cal {brier_cal:.3f}")
        if h == 3:
            rel = reliability_table(proba_cal, y_cls)
            rel_str = " | ".join(f"p={a:.2f}->f={b:.2f}(n={c})" for a, b, c in rel)
            print(f"  reliability storm (cal): {rel_str}")
        print(f"  события: поймано {hits}/{hits+miss}  event-recall={recall_ev:.1f}%  event-precision={prec_ev:.1f}%")
        print(f"  McNemar hybrid vs median: b01={b01} b10={b10} p={pval:.4f}")
        print(f"  accuracy по годам теста: {year_str}")
        if not np.isnan(lpval):
            print(f"  LightGBM +/-1.5: {lgb_ok:.1f}%  McNemar hybrid vs LGBM: b01={lb01} b10={lb10} p={lpval:.4f}")


if __name__ == "__main__":
    main()
