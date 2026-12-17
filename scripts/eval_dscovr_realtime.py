"""Тест модели на реальных L1-данных DSCOVR (буря G5, 10-11 мая 2024).

Отличие от OMNI2: временные метки DSCOVR — момент измерения в точке L1,
БЕЗ сдвига ко времени прихода к Земле. Это именно те данные, которые NOAA
публикует в реальном времени (источник тот же — обработанные файлы SWPC).

Что измеряем:
  1. Фактический сдвиг L1->OMNI: кросс-корреляция часовых рядов DSCOVR vs OMNI.
  2. Прогноз Kp моделью Chronos-2 hybrid, где ковариаты — часовые агрегаты
     DSCOVR L1 «как есть» (наивный реальный режим), против базовой линии
     на OMNI-ковариатах для тех же точек.
  3. Главный кейс: буря G5 10-11 мая 2024 — ловит ли модель подъём до Kp=9
     на сырых L1-данных.

Контекст Kp и Dst — из OMNI (в реальном времени доступны estimated Kp от
NOAA и quicklook Dst от Kyoto — принимаем это допущение).

Результат: data/plots/dscovr_realtime.json + dscovr_may2024.png
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from swxlib.dataset import build_kp_dataset
from scripts.eval_rigorous import STORM_KP, snap
from scripts.eval_storm_tiers import STRONG_KP, fit_params_on_val, predict_with_params

FILL = -9999.0
DSC_DIR = Path("data/warehouse/dscovr")
TEST_START = pd.Timestamp("2024-05-10 00:00")
TEST_END = pd.Timestamp("2024-05-13 23:00")


def read_nc_dir(kind: str) -> pd.DataFrame:
    """Прочитать все 1-мин NetCDF продукта kind ('mag'|'wind') в длинный кадр."""
    import netCDF4 as nc

    frames = []
    for f in sorted((DSC_DIR / kind / "2024").glob("*.nc")):
        ds = nc.Dataset(f)
        t = pd.to_datetime(np.asarray(ds["time"][:]), unit="ms", utc=True).tz_localize(None)
        fill_flag = np.asarray(ds["fill_flag"][:])
        rec = {"time": t}
        if kind == "mag":
            for v in ("bt", "by_gsm", "bz_gsm"):
                rec[v] = np.asarray(ds[v][:], dtype=float)
        else:
            for v in ("proton_speed", "proton_density"):
                rec[v] = np.asarray(ds[v][:], dtype=float)
        df = pd.DataFrame(rec)
        df.loc[fill_flag != 0, [c for c in rec if c != "time"]] = np.nan
        frames.append(df)
        ds.close()
    out = pd.concat(frames).drop_duplicates("time").set_index("time").sort_index()
    out = out.mask(out.abs() > 9000)
    return out


def to_hourly(df1m: pd.DataFrame, min_cov: float = 0.5) -> pd.DataFrame:
    """Часовые средние; час валиден, если покрыт >= min_cov минут."""
    g = df1m.resample("1h")
    mean = g.mean()
    cov = g.count().max(axis=1) / 60.0
    return mean[cov >= min_cov]


def lag_estimate(a: pd.Series, b: pd.Series, max_lag: int = 4) -> tuple[int, float]:
    """Лаг максимальной кросс-корреляции: b относительно a (часы)."""
    best = (0, -2.0)
    for lag in range(-max_lag, max_lag + 1):
        bb = b.shift(-lag)
        both = pd.concat([a, bb], axis=1).dropna()
        if len(both) < 100:
            continue
        c = float(both.iloc[:, 0].corr(both.iloc[:, 1]))
        if c > best[1]:
            best = (lag, c)
    return best


def build_inputs(pos_range, kp, cov_src, dst):
    """Собрать входы Chronos для точек pos_range из массивов ковариат."""
    import torch

    CONTEXT, MAX_STEPS = 512, 24
    inputs = []
    for p in pos_range:
        inputs.append({
            "target": torch.tensor(kp[p - CONTEXT:p], dtype=torch.float32),
            "past_covariates": {
                "bz": torch.tensor(cov_src["bz"][p - CONTEXT:p], dtype=torch.float32),
                "vsw": torch.tensor(cov_src["vsw"][p - CONTEXT:p], dtype=torch.float32),
                "density": torch.tensor(cov_src["den"][p - CONTEXT:p], dtype=torch.float32),
                "dst": torch.tensor(dst[p - CONTEXT:p], dtype=torch.float32),
                "bz_roll3": torch.tensor(cov_src["bz_roll3"][p - CONTEXT:p], dtype=torch.float32),
                "dvsw": torch.tensor(cov_src["dvsw"][p - CONTEXT:p], dtype=torch.float32),
            },
        })
    return inputs


def main() -> None:
    print("=== чтение DSCOVR 1-min ===")
    mag = read_nc_dir("mag")
    wind = read_nc_dir("wind")
    print(f"mag: {len(mag)} мин, {mag.index.min()} .. {mag.index.max()}")
    print(f"wind: {len(wind)} мин, {wind.index.min()} .. {wind.index.max()}")

    l1 = mag.join(wind, how="outer").sort_index()
    l1h = to_hourly(l1)
    l1h["vsw"] = l1h["proton_speed"]
    l1h["den"] = l1h["proton_density"]
    l1h["bz"] = l1h["bz_gsm"]
    print(f"часовых точек L1: {len(l1h)} ({l1h.index.min()} .. {l1h.index.max()})")

    # --- OMNI эталон ---
    df = build_kp_dataset(range(2024, 2025), horizons=(24,), lags=None)
    omni = df.copy()

    # --- 1. Фактический сдвиг L1 -> OMNI ---
    print("\n=== сдвиг L1 -> OMNI (кросс-корреляция часовых рядов) ===")
    omni_ref = omni[["speed", "bz_gsm", "density"]].rename(
        columns={"speed": "vsw_omni", "bz_gsm": "bz_omni", "density": "den_omni"})
    overlap = l1h[["vsw", "bz", "den"]].join(omni_ref, how="inner").dropna()
    lag_v, c_v = lag_estimate(overlap["vsw"], overlap["vsw_omni"])
    lag_bz, c_bz = lag_estimate(overlap["bz"], overlap["bz_omni"])
    print(f"vsw: лаг {lag_v} ч (corr={c_v:.3f})   bz: лаг {lag_bz} ч (corr={c_bz:.3f})")
    print(f"расхождение значений: vsw mean |d|={float((overlap['vsw']-overlap['vsw_omni']).abs().mean()):.1f} км/с, "
          f"bz mean |d|={float((overlap['bz']-overlap['bz_omni']).abs().mean()):.2f} нТл")

    # --- 2. Прогнозный эксперимент ---
    # Единая часовая сетка: объединяем OMNI (kp, dst, эталонные ковариаты) и L1-ковариаты.
    grid = omni[["kp", "dst", "bz_gsm", "speed", "density"]].join(
        l1h[["bz", "vsw", "den", "by_gsm", "bt"]], how="left"
    )
    # позиции тестовых точек в общей сетке
    test_times = grid.loc[TEST_START:TEST_END].index
    test_times = [t for t in test_times if pd.notna(grid.loc[t, "bz"])]

    kp_arr = grid["kp"].ffill().to_numpy(dtype=np.float32)
    dst_arr = grid["dst"].fillna(0).to_numpy(dtype=np.float32)
    idx_of = {t: i for i, t in enumerate(grid.index)}
    pos = np.array([idx_of[t] for t in test_times], dtype=int)
    pos = pos[pos >= 512]

    # вариант A: ковариаты OMNI; вариант B: ковариаты L1 (DSCOVR)
    bz_omni = grid["bz_gsm"].fillna(0)
    vsw_omni = grid["speed"].fillna(grid["speed"].median())
    den_omni = grid["density"].fillna(grid["density"].median())
    cov_omni = {
        "bz": bz_omni.to_numpy(dtype=np.float32),
        "vsw": vsw_omni.to_numpy(dtype=np.float32),
        "den": den_omni.to_numpy(dtype=np.float32),
        "bz_roll3": bz_omni.rolling(3, min_periods=1).mean().to_numpy(dtype=np.float32),
        "dvsw": vsw_omni.diff().fillna(0).clip(-100, 100).to_numpy(dtype=np.float32),
    }
    bz_l1 = grid["bz"].fillna(0)
    vsw_l1 = grid["vsw"].fillna(grid["vsw"].median())
    den_l1 = grid["den"].fillna(grid["den"].median())
    cov_l1 = {
        "bz": bz_l1.to_numpy(dtype=np.float32),
        "vsw": vsw_l1.to_numpy(dtype=np.float32),
        "den": den_l1.to_numpy(dtype=np.float32),
        "bz_roll3": bz_l1.rolling(3, min_periods=1).mean().to_numpy(dtype=np.float32),
        "dvsw": vsw_l1.diff().fillna(0).clip(-100, 100).to_numpy(dtype=np.float32),
    }

    # пороги hybrid — из val 2023 (кэш rigorous)
    z = np.load("data/plots/rigorous_cache.npz", allow_pickle=True)
    params = fit_params_on_val(list(z["val_rows"]), z["val_kp"])

    import torch
    from chronos import Chronos2Pipeline
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=device, dtype=torch.float32)

    results = {}
    preds_by_variant = {}
    for tag, cov in (("omni", cov_omni), ("l1_dscovr", cov_l1)):
        inputs = build_inputs(pos, kp_arr, cov, dst_arr)
        rows = []
        batch = 32
        for i in range(0, len(inputs), batch):
            chunk_inp = inputs[i:i + batch]
            chunk_pos = pos[i:i + batch]
            pred = pipe.predict(chunk_inp, prediction_length=24)
            for j, p in enumerate(chunk_pos):
                q = pred[j].cpu().numpy() if isinstance(pred[j], torch.Tensor) else np.asarray(pred[j])
                if q.ndim == 3:
                    q = q[0]
                rows.append({"p": int(p),
                             "bz": float(cov["bz"][p - 1]), "vsw": float(cov["vsw"][p - 1]),
                             "dvsw": float(cov["dvsw"][p - 1]), "dst": float(dst_arr[p - 1]),
                             "bz_trend": float(cov["bz"][p - 1] - cov["bz"][p - 4]),
                             "q": q})
        hres = {}
        for h in (3, 6, 10, 24):
            yt = np.array([float(kp_arr[r["p"] + h]) for r in rows])
            yp = snap(predict_with_params(rows, params, h))
            err = np.abs(yp - yt)
            hres[str(h)] = {
                "acc05": float((err <= 0.5).mean() * 100),
                "acc10": float((err <= 1.0).mean() * 100),
                "acc15": float((err <= 1.5).mean() * 100),
                "mae": float(err.mean()),
                "storm_hours_true": int((yt >= STORM_KP).sum()),
                "storm_hours_pred": int((yp >= STORM_KP).sum()),
                "g3_hours_true": int((yt >= STRONG_KP).sum()),
                "g3_hours_pred": int((yp >= STRONG_KP).sum()),
                "g3_recall": float(((yt >= STRONG_KP) & (yp >= STRONG_KP)).sum()
                                   / max((yt >= STRONG_KP).sum(), 1)),
            }
        results[tag] = hres
        preds_by_variant[tag] = rows
        m3 = hres["3"]
        print(f"\n{tag}: n={len(rows)}  h=3: ±0.5={m3['acc05']:.0f}% ±1.0={m3['acc10']:.0f}% "
              f"±1.5={m3['acc15']:.0f}% MAE={m3['mae']:.2f} | "
              f"часы G3+: true={m3['g3_hours_true']} pred={m3['g3_hours_pred']} "
              f"recall={m3['g3_recall']*100:.0f}%")

    out = {
        "lag_estimate": {"vsw_lag_h": lag_v, "vsw_corr": c_v, "bz_lag_h": lag_bz, "bz_corr": c_bz},
        "n_points": int(len(pos)),
        "results": results,
    }
    with open("data/plots/dscovr_realtime.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # --- график: буря G5 10-11 мая 2024 ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    times = [grid.index[r["p"]] for r in preds_by_variant["omni"]]
    h = 3
    yt = [float(kp_arr[r["p"] + h]) for r in preds_by_variant["omni"]]
    for tag, style, lab in (("omni", "-", "прогноз на OMNI (сдвинутые)"),
                            ("l1_dscovr", "-", "прогноз на DSCOVR L1 (как есть)")):
        yp = snap(predict_with_params(preds_by_variant[tag], params, h))
        axes[0].plot(times, yp, style, label=lab, lw=1.6)
    axes[0].plot(times, yt, "k-", label="факт Kp (h+3)", lw=2.2)
    axes[0].axhline(7, color="r", ls="--", alpha=0.5, label="G3 (Kp=7)")
    axes[0].axhline(5, color="orange", ls="--", alpha=0.5, label="G1 (Kp=5)")
    axes[0].set_ylabel("Kp")
    axes[0].set_title("Буря G5 10-11 мая 2024: прогноз h=3 ч на OMNI vs сырые L1 DSCOVR")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3)
    l1_seg = l1h.loc[pd.Timestamp("2024-05-09"):TEST_END]
    axes[1].plot(l1_seg.index, l1_seg["bz"], "b-", lw=1.2, label="Bz GSM (DSCOVR L1)")
    ax2 = axes[1].twinx()
    ax2.plot(l1_seg.index, l1_seg["vsw"], color="orange", lw=1.2, label="Vsw")
    ax2.set_ylabel("Vsw, км/с")
    axes[1].set_ylabel("Bz, нТл")
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="upper left", fontsize=9)
    ax2.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig("data/plots/dscovr_may2024.png", dpi=150)
    print("\nсохранено data/plots/dscovr_realtime.json, data/plots/dscovr_may2024.png")


if __name__ == "__main__":
    main()
