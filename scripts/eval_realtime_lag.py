"""Симуляция условий реального времени: сдвиг L1 -> Земля 30-60 минут.

OMNI2 сдвинут ко времени прихода плазмы к носу головной ударной волны,
а NOAA реального времени публикует измерения аппаратов в точке L1.
Плазма, измеренная в L1 в момент u, достигает Земли в u+tau (tau ~ 30-60 мин),
поэтому X_OMNI(u+tau) = X_L1(u). Модель, обученная на OMNI и применённая
к «сырым» L1-данным, получает вход, смещённый на tau относительно обучения.

На часовой сетке смещение представимо целым числом часов: берём tau = 1 ч
как верхнюю границу диапазона 30-60 мин (30 мин ~ середина между 0 и 1 ч).

Сценарии (ковариаты сдвинуты на d часов, контекст Kp не меняется):
  d=+1 «наивный L1»:   реальные L1-данные поданы как есть, без перепривязки
                       по времени (смещение проигнорировано);
  d=+1 «скорр. L1»:    смещение учтено: для Kp(t+h) берём шаг h-1 из прогноза
                       (у модели есть на tau больше информации о драйвере);
  d=-1 «устаревший»:   нижняя граница — данные на час старше меток
                       (модель деградации при задержках/пропусках в потоке).

Предсказания Chronos-2 кэшируются: data/plots/lag_cache_d{+1,-1}.npz
Результат: data/plots/realtime_lag.json
"""

from __future__ import annotations

import json
import os

import numpy as np

from swxlib.dataset import build_kp_dataset
from scripts.eval_rigorous import (
    HORIZONS, STORM_KP, TOLERANCE, CONTEXT, MAX_STEPS, snap,
    predict_with_params, true_values, q_index_from_params,
)
from scripts.eval_storm_tiers import (
    STRONG_KP, fit_params_on_val, fit_strong_rule, regression_metrics,
    binary_detection,
)

SHIFTS = (+1, -1)


def predict_shifted(shift: int, params) -> dict:
    """Прогнать Chronos-2 на тестовых точках с ковариатами, сдвинутыми на shift ч."""
    cache = f"data/plots/lag_cache_d{shift:+d}.npz"
    if os.path.exists(cache):
        print(f"загрузка из кэша: {cache}")
        z = np.load(cache, allow_pickle=True)
        return {"rows": list(z["rows"]), "kp": z["kp"]}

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
    dst = df["dst"].fillna(0).to_numpy(dtype=np.float32)
    bz_roll3 = bz_s.rolling(3, min_periods=1).mean().to_numpy(dtype=np.float32)
    dvsw = vsw_s.diff().fillna(0).clip(-100, 100).to_numpy(dtype=np.float32)
    n = len(kp)

    def sh(arr):
        """Значение arr в метке времени i = исходное arr[i+shift] (L1-сдвиг)."""
        out = np.empty_like(arr)
        if shift >= 0:
            out[: n - shift] = arr[shift:]
            out[n - shift:] = arr[n - 1]
        else:
            out[-shift:] = arr[: n + shift]
            out[: -shift] = arr[0]
        return out

    bz_s2, vsw_s2, den_s2 = sh(bz), sh(vsw), sh(den)
    dst_s2, bzr_s2, dvsw_s2 = sh(dst), sh(bz_roll3), sh(dvsw)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=device, dtype=torch.float32)

    year = df.index.year
    pos = np.where(year >= 2024)[0]
    pos = pos[pos >= CONTEXT]
    pos = pos[pos <= n - MAX_STEPS - 1]
    pos = pos[::6]

    rows = []
    batch = 32
    for i in range(0, len(pos), batch):
        chunk = pos[i:i + batch]
        inputs = [{
            "target": torch.tensor(kp[p - CONTEXT:p], dtype=torch.float32),
            "past_covariates": {
                "bz": torch.tensor(bz_s2[p - CONTEXT:p], dtype=torch.float32),
                "vsw": torch.tensor(vsw_s2[p - CONTEXT:p], dtype=torch.float32),
                "density": torch.tensor(den_s2[p - CONTEXT:p], dtype=torch.float32),
                "dst": torch.tensor(dst_s2[p - CONTEXT:p], dtype=torch.float32),
                "bz_roll3": torch.tensor(bzr_s2[p - CONTEXT:p], dtype=torch.float32),
                "dvsw": torch.tensor(dvsw_s2[p - CONTEXT:p], dtype=torch.float32),
            },
        } for p in chunk]
        pred = pipe.predict(inputs, prediction_length=MAX_STEPS)
        for j, p in enumerate(chunk):
            q = pred[j].cpu().numpy() if isinstance(pred[j], torch.Tensor) else np.asarray(pred[j])
            if q.ndim == 3:
                q = q[0]
            rows.append({
                "p": int(p),
                # драйверы — тоже из сдвинутого потока (как было бы в реальном времени)
                "bz": float(bz_s2[p - 1]),
                "vsw": float(vsw_s2[p - 1]),
                "dvsw": float(dvsw_s2[p - 1]),
                "dst": float(dst_s2[p - 1]),
                "bz_trend": float(bz_s2[p - 1] - bz_s2[p - 4]) if p >= 4 else 0.0,
                "q": q,
            })
        if (i // batch) % 10 == 0:
            print(f"  shift={shift:+d}: {i + len(chunk)}/{len(pos)}", flush=True)

    np.savez(cache, rows=np.array(rows, dtype=object), kp=kp)
    print(f"кэш сохранён: {cache}")
    return {"rows": rows, "kp": kp}


def predict_step(rows, params, h, step_offset=0):
    """Прогноз hybrid для горизонта h; step_offset=-1 берёт шаг h-1 (учтённый L1-лаг)."""
    return snap(np.array([
        float(r["q"][q_index_from_params(r["bz"], r["vsw"], r["dvsw"], r["bz_trend"], h, params),
                     h - 1 + step_offset])
        for r in rows
    ]))


def scenario_metrics(rows, kp, params, h, step_offset=0):
    yt = true_values(rows, kp, h)
    yp = predict_step(rows, params, h, step_offset)
    out = regression_metrics(yt, yp)
    for thr, key in ((STORM_KP, "ge5"), (STRONG_KP, "ge7")):
        d = binary_detection(yt, yp, thr)
        out[key] = {
            "event_recall": d["event"]["recall"], "event_far": d["event"]["far"],
            "event_precision": d["event"]["precision"],
            "hits": d["event"]["hits"], "n_true": d["event"]["n_true_events"],
            "false_alarms": d["event"]["false_alarms"],
            "recall_ci95": d["event"]["recall_ci95"],
            "hss": d["point"]["hss"],
        }
    return out


def fmt(s):
    return (f"±1.5={s['acc15']:.1f}% MAE={s['mae']:.2f} | "
            f"Kp>=5: rec={s['ge5']['event_recall']*100:.0f}% FAR={s['ge5']['event_far']*100:.0f}% | "
            f"Kp>=7: rec={s['ge7']['event_recall']*100:.0f}% FAR={s['ge7']['event_far']*100:.0f}%")


def main() -> None:
    # пороги и правила — только из val (без GPU: кэш rigorous)
    z = np.load("data/plots/rigorous_cache.npz", allow_pickle=True)
    val_rows, val_kp = list(z["val_rows"]), z["val_kp"]
    test_rows, test_kp = list(z["test_rows"]), z["test_kp"]
    params = fit_params_on_val(val_rows, val_kp)

    print("=== сценарий d=0 (OMNI, базовый) — из кэша ===")
    base = {h: scenario_metrics(test_rows, test_kp, params, h) for h in HORIZONS}

    results = {"d0_omni": {str(h): base[h] for h in HORIZONS}}

    print("\n=== сценарий d=+1 (L1-данные, сдвиг +1 ч) ===")
    data_p = predict_shifted(+1, params)
    naive = {h: scenario_metrics(data_p["rows"], data_p["kp"], params, h) for h in HORIZONS}
    corr = {h: scenario_metrics(data_p["rows"], data_p["kp"], params, h, step_offset=-1)
            for h in HORIZONS if h >= 2}
    results["d+1_naive"] = {str(h): naive[h] for h in HORIZONS}
    results["d+1_corrected"] = {str(h): corr[h] for h in corr}

    print("\n=== сценарий d=-1 (устаревшие данные, -1 ч) ===")
    data_m = predict_shifted(-1, params)
    stale = {h: scenario_metrics(data_m["rows"], data_m["kp"], params, h) for h in HORIZONS}
    results["d-1_stale"] = {str(h): stale[h] for h in HORIZONS}

    print("\n===== ИТОГ: чувствительность к сдвигу L1 (тест 2024-2025) =====")
    for h in HORIZONS:
        print(f"\nh={h} ч:")
        print(f"  d=0  OMNI (база):     {fmt(base[h])}")
        print(f"  d=+1 наивный L1:      {fmt(naive[h])}")
        if h in corr:
            print(f"  d=+1 скорректир. L1:  {fmt(corr[h])}")
        print(f"  d=-1 устаревший:      {fmt(stale[h])}")

    with open("data/plots/realtime_lag.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\nсохранено data/plots/realtime_lag.json")


if __name__ == "__main__":
    main()
