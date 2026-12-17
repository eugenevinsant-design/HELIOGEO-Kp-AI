"""Полный натурный тест на L1-архиве DSCOVR/ACE 2022-2025 (все бури).

Варианты входа (ковариаты):
  omni      — OMNI2 (земной сдвиг, усреднение) — базовая линия;
  l1_dscovr — только DSCOVR, метки L1, без сдвига (наивный реальный режим);
  l1_merged — DSCOVR, дыры заполнены ACE (имитация переключения источников SWPC).

Цель/контекст Kp и Dst — из OMNI (прокси: estimated Kp + quicklook Dst).
Точки прогноза: все часы окон [start-24ч, end+24ч] вокруг каждой бури Kp>=5
(склейка разрывов <=6 ч), 2022-01-23 .. 2025-12-31 (512 ч контекста до окна).

Вывод: data/plots/l1_archive.json + компактный лог.
Промежуточный часовой ряд L1: data/warehouse/l1_hourly.pkl (для xcal).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from swxlib.dataset import build_kp_dataset
from swxlib.parse_l1 import parse_ace_mag, parse_ace_swepam
from scripts.eval_rigorous import STORM_KP, snap, find_events
from scripts.eval_storm_tiers import STRONG_KP, fit_params_on_val, predict_with_params

YEARS = (2022, 2023, 2024, 2025)
MIN_COV = 0.5
CTX = 512
HOURLY_PKL = Path("data/warehouse/l1_hourly.pkl")
# Явный сдвиг L1->магнитосфера (измерено в eval_dscovr_realtime: ~1 ч Bz, ~2 ч Vsw).
DEFAULT_TAU_MAG_H = 1
DEFAULT_TAU_WIND_H = 2


def read_dscovr_all() -> pd.DataFrame:
    import netCDF4 as nc

    rows = []
    for kind, cols in (("mag", ("bt", "by_gsm", "bz_gsm")),
                       ("wind", ("proton_speed", "proton_density"))):
        for f in sorted(Path(f"data/warehouse/dscovr/{kind}").glob("*/*.nc")):
            try:
                ds = nc.Dataset(f)
                t = pd.to_datetime(np.asarray(ds["time"][:]), unit="ms", utc=True).tz_localize(None)
                fill = np.asarray(ds["fill_flag"][:]) if "fill_flag" in ds.variables else np.zeros(len(t), dtype=int)
                rec = {"time": t}
                for c in cols:
                    rec[c] = np.where(fill == 0, np.asarray(ds[c][:], dtype=float), np.nan)
                rows.append(pd.DataFrame(rec))
                ds.close()
            except Exception:
                continue
    df = pd.concat(rows).set_index("time").sort_index()
    # НЕ drop_duplicates("time"): метки mag и wind совпадают по мс,
    # дедупликация выбрасывала бы все wind-строки (остались бы пустые vsw/den).
    df = df.groupby(level=0).mean(numeric_only=True)
    df = df.mask(df.abs() > 9000)
    out = pd.DataFrame({
        "d_bz": df["bz_gsm"], "d_by": df["by_gsm"], "d_bt": df["bt"],
        "d_vsw": df["proton_speed"], "d_den": df["proton_density"],
    })
    return out


def read_ace_all() -> pd.DataFrame:
    recs = []
    for f in sorted(Path("data/warehouse/ace").glob("*/*.txt")):
        try:
            text = f.read_text(errors="ignore")
            if "mag" in f.name:
                recs += parse_ace_mag(text)
            elif "swepam" in f.name:
                recs += parse_ace_swepam(text)
        except Exception:
            continue
    if not recs:
        return pd.DataFrame()
    df = pd.DataFrame(recs).drop_duplicates("time").set_index("time").sort_index()
    df.index = df.index.tz_localize(None) if df.index.tz is not None else df.index
    out = pd.DataFrame({
        "a_bz": df.get("bz_gsm"), "a_vsw": df.get("speed"), "a_den": df.get("density"),
    })
    return out.mask(out.abs() > 9000)


def hourly(df: pd.DataFrame) -> pd.DataFrame:
    g = df.resample("1h")
    mean = g.mean()
    cov = g.count().max(axis=1) / 60.0
    return mean[cov >= MIN_COV]


def build_l1_hourly() -> pd.DataFrame:
    if HOURLY_PKL.exists():
        return pd.read_pickle(HOURLY_PKL)
    d = hourly(read_dscovr_all())
    print(f"DSCOVR часов: {len(d)}")
    a = hourly(read_ace_all())
    print(f"ACE часов: {len(a)}")
    m = d.join(a, how="outer").sort_index()
    for base, dc, ac in (("bz", "d_bz", "a_bz"), ("vsw", "d_vsw", "a_vsw"), ("den", "d_den", "a_den")):
        m[f"m_{base}"] = m[dc].fillna(m[ac])
    m.to_pickle(HOURLY_PKL)
    return m


def variant_arrays(grid, prefix, tau_mag_h: int = 0, tau_wind_h: int = 0):
    """Часовые ковариаты; tau_* > 0 сдвигает ряд вперёд (L1->земное время).

    Сдвиг применяется к самому ряду до построения производных, поэтому
    bz_roll3/dvsw считаются уже на выровненном времени.
    """
    bz = grid[f"{prefix}bz"]
    vsw = grid[f"{prefix}vsw"]
    den = grid[f"{prefix}den"]
    if tau_mag_h:
        bz = bz.shift(tau_mag_h)
    if tau_wind_h:
        vsw = vsw.shift(tau_wind_h)
        den = den.shift(tau_wind_h)
    bz = bz.fillna(0)
    vsw = vsw.fillna(vsw.median())
    den = den.fillna(den.median())
    return {
        "bz": bz.to_numpy(dtype=np.float32),
        "vsw": vsw.to_numpy(dtype=np.float32),
        "den": den.to_numpy(dtype=np.float32),
        "bz_roll3": bz.rolling(3, min_periods=1).mean().to_numpy(dtype=np.float32),
        "dvsw": vsw.diff().fillna(0).clip(-100, 100).to_numpy(dtype=np.float32),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau-mag", type=int, default=DEFAULT_TAU_MAG_H,
                    help="сдвиг Bz L1->Земля, ч (0 = наивный режим)")
    ap.add_argument("--tau-wind", type=int, default=DEFAULT_TAU_WIND_H,
                    help="сдвиг Vsw/Np L1->Земля, ч (0 = наивный режим)")
    ap.add_argument("--min-cov", type=float, default=0.8,
                    help="мин. покрытие bz и vsw в окне контекста")
    ap.add_argument("--max-gap", type=int, default=6,
                    help="макс. допустимая дыра L1 в окне, ч")
    ap.add_argument("--with-tau-variant", action="store_true",
                    help="добавить вариант l1_tau со сдвигом tau (помимо наивного)")
    args = ap.parse_args()

    print("=== сборка часовых L1-рядов 2022-2025 ===")
    l1 = build_l1_hourly()

    df = build_kp_dataset(range(2022, 2026), horizons=(24,), lags=None)
    grid = df[["kp", "dst", "bz_gsm", "speed", "density"]].rename(columns={
        "bz_gsm": "o_bz", "speed": "o_vsw", "density": "o_den"}).join(l1, how="left")

    # события-бури по фактическому Kp
    kp_s = grid["kp"]
    events = find_events((kp_s >= STORM_KP).fillna(False).to_numpy(), gap=6)
    t0min = grid.index[0] + pd.Timedelta(hours=CTX)
    events = [(s, e) for s, e in events if grid.index[s] >= t0min]
    ev_strong = find_events((kp_s >= STRONG_KP).fillna(False).to_numpy(), gap=6)
    ev_strong = [(s, e) for s, e in ev_strong if grid.index[s] >= t0min]
    print(f"бурь G1+: {len(events)}, G3+: {len(ev_strong)}")

    # точки прогноза: окна вокруг бурь
    idx = np.arange(len(grid))
    mask = np.zeros(len(grid), dtype=bool)
    for s, e in events:
        lo = max(0, s - 24)
        hi = min(len(grid), e + 24)
        mask[lo:hi] = True
    mask[:CTX] = False
    mask[-25:] = False
    pos_all = idx[mask]

    # валидность по каждому каналу (bz, vsw, den): покрытие в окне >= min_cov,
    # максимальная непрерывная дыра в окне <= max_gap.
    def rolling_max_gap(mask_series: pd.Series, window: int) -> np.ndarray:
        """Максимальная дыра (False) в скользящем окне длины window."""
        vals = mask_series.fillna(False).astype(int).to_numpy()
        out = np.zeros(len(vals), dtype=int)
        from collections import deque
        # O(n): держим индексы нулей в окне [i-window+1, i],
        # out[i] = длина текущей серии нулей (включая i, если vals[i]==0).
        zeros = deque()
        for i, v in enumerate(vals):
            if v == 0:
                zeros.append(i)
            while zeros and zeros[0] <= i - window:
                zeros.popleft()
            out[i] = (i - zeros[0] + 1) if zeros else 0
        return out

    chans = []
    for col in ("m_bz", "m_vsw", "m_den"):
        if col not in grid.columns:
            continue
        cov = grid[col].notna().rolling(CTX).mean().to_numpy()
        gap = rolling_max_gap(grid[col].notna(), CTX)
        chans.append((cov >= args.min_cov) & (gap <= args.max_gap))
    if chans:
        valid = np.logical_and.reduce(chans)
    else:
        valid = np.ones(len(grid), dtype=bool)
    pos = pos_all[valid[pos_all]]
    print(f"точек прогноза: {len(pos)} (из {len(pos_all)}; "
          f"valid=min_cov {args.min_cov:.0%} & max_gap {args.max_gap} ч)")

    # пороги hybrid — из val 2023
    z = np.load("data/plots/rigorous_cache.npz", allow_pickle=True)
    params = fit_params_on_val(list(z["val_rows"]), z["val_kp"])

    kp_arr = grid["kp"].ffill().to_numpy(dtype=np.float32)
    dst_arr = grid["dst"].fillna(0).to_numpy(dtype=np.float32)

    import torch
    from chronos import Chronos2Pipeline
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=device, dtype=torch.float32)

    results = {}
    variants = [("o", 0, 0), ("d", 0, 0), ("m", 0, 0)]
    if args.with_tau_variant:
        # l1_tau: только DSCOVR/merged, но со сдвигом L1->Земля
        variants.append(("m", args.tau_mag, args.tau_wind))
    for tag, tmag, twin in variants:
        vkey = tag if not (tmag or twin) else f"{tag}_tau"
        cov = variant_arrays(grid, f"{tag}_", tau_mag_h=tmag, tau_wind_h=twin)
        rows = []
        batch = 32
        for i in range(0, len(pos), batch):
            chunk = pos[i:i + batch]
            inputs = [{
                "target": torch.tensor(kp_arr[p - CTX:p], dtype=torch.float32),
                "past_covariates": {
                    "bz": torch.tensor(cov["bz"][p - CTX:p], dtype=torch.float32),
                    "vsw": torch.tensor(cov["vsw"][p - CTX:p], dtype=torch.float32),
                    "density": torch.tensor(cov["den"][p - CTX:p], dtype=torch.float32),
                    "dst": torch.tensor(dst_arr[p - CTX:p], dtype=torch.float32),
                    "bz_roll3": torch.tensor(cov["bz_roll3"][p - CTX:p], dtype=torch.float32),
                    "dvsw": torch.tensor(cov["dvsw"][p - CTX:p], dtype=torch.float32),
                },
            } for p in chunk]
            pred = pipe.predict(inputs=list(chunk_inp for chunk_inp in inputs), prediction_length=24)
            for j, p in enumerate(chunk):
                q = pred[j].cpu().numpy() if isinstance(pred[j], torch.Tensor) else np.asarray(pred[j])
                if q.ndim == 3:
                    q = q[0]
                rows.append({"p": int(p),
                             "bz": float(cov["bz"][p - 1]), "vsw": float(cov["vsw"][p - 1]),
                             "dvsw": float(cov["dvsw"][p - 1]), "dst": float(dst_arr[p - 1]),
                             "bz_trend": float(cov["bz"][p - 1] - cov["bz"][p - 4]),
                             "q": q})
            if (i // batch) % 25 == 0:
                print(f"  {vkey}: {i + len(chunk)}/{len(pos)}", flush=True)

        hres = {}
        for h in (3, 6, 10, 24):
            yt = np.array([float(kp_arr[r["p"] + h]) for r in rows])
            yp = snap(predict_with_params(rows, params, h))
            err = np.abs(yp - yt)
            # событийный recall: доля бурь, где есть хоть один прогноз >= порога
            # внутри окна бури (точки привязаны к глобальной сетке)
            pred_in_ev = {}
            for r, pv in zip(rows, yp):
                pred_in_ev[int(r["p"])] = pv
            def ev_recall(thr, evs):
                hit = 0
                for s, e in evs:
                    ok = any(pred_in_ev.get(p - h, None) is not None and pred_in_ev[p - h] >= thr
                             for p in range(s, e) if (p - h) in pred_in_ev)
                    hit += int(ok)
                return hit, len(evs)
            h5, n5 = ev_recall(STORM_KP, events)
            h7, n7 = ev_recall(STRONG_KP, ev_strong)
            hres[str(h)] = {
                "acc05": float((err <= 0.5).mean() * 100),
                "acc15": float((err <= 1.5).mean() * 100),
                "mae": float(err.mean()),
                "g3_bias": float((yp - yt)[yt >= STRONG_KP].mean()) if (yt >= STRONG_KP).sum() else None,
                "ev5_recall": h5 / max(n5, 1), "ev5_n": n5,
                "ev7_recall": h7 / max(n7, 1), "ev7_n": n7,
            }
        name = {"o": "omni", "d": "l1_dscovr", "m": "l1_merged"}[tag]
        if vkey.endswith("_tau"):
            name = "l1_tau"
        results[name] = hres
        m3 = hres["3"]
        print(f"{name}: h=3 ±0.5={m3['acc05']:.0f}% MAE={m3['mae']:.2f} "
              f"ev5={m3['ev5_recall']*100:.0f}% ({m3['ev5_n']}) ev7={m3['ev7_recall']*100:.0f}% ({m3['ev7_n']})",
              flush=True)

    out = {
        "n_points": int(len(pos)),
        "n_events_g1": len(events),
        "n_events_g3": len(ev_strong),
        "validity": {"min_cov": args.min_cov, "max_gap_h": args.max_gap},
        "tau": {"mag_h": args.tau_mag, "wind_h": args.tau_wind,
                "applied_variant": "l1_tau" if args.with_tau_variant else None},
        "results": results,
    }
    Path("data/plots/l1_archive.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
    print("сохранено data/plots/l1_archive.json")


if __name__ == "__main__":
    main()
