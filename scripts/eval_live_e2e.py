"""E2E live-оценка forecast_now без --archive против оперативного Kp.

Прод-контур: build_live_frame -> forecast_kp (контекст 512 ч) -> сравнение с
правдой "что было": kp_est из накопителя (приоритет), GFZ (warehouse, не
tempfile-кэш), OMNI фолбэк; truth source тегируется по каждой точке.
Правила честности: точек < 300 -> "мало данных"; окно ветра 05-17.11.2026
исключает точки, чей контекст пересекает дыру; один сломанный forecast_kp ->
skipped, не падение. Накопитель: data/live/accum И $SWX_DATA/live/accum,
чтение tolerant (parquet -> pickle -> None). Выход: data/plots/live_eval.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from swxlib.forecast_kp import CONTEXT, forecast_kp
    from swxlib.live_context import build_live_frame
except ImportError as e:
    print("ERR import (PYTHONPATH=. из корня репо, py -3.13):", e)
    sys.exit(2)

HORIZONS = (3, 6, 10, 24)
STORM_KP = 5.0
STRONG_KP = 7.0
TOLERANCE = 1.5
EVENT_GAP = 6
MIN_POINTS = 300
WIND_GAP = (pd.Timestamp("2026-11-05"), pd.Timestamp("2026-11-17"))
START = pd.Timestamp("2025-11-24 00:00")
OUT = Path("data/plots/live_eval.json")


def snap(x):
    return np.clip(np.round(np.asarray(x, dtype=float) * 3) / 3, 0.0, 9.0)


def to_class(kp):
    kp = np.asarray(kp, dtype=float)
    out = np.zeros_like(kp, dtype=int)
    out[(kp >= 4) & (kp < 5)] = 1
    out[kp >= 5] = 2
    return out


def find_events(mask, gap=EVENT_GAP):
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return []
    ev, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev <= gap:
            prev = i
        else:
            ev.append((start, prev + 1)); start = prev = i
    ev.append((start, prev + 1))
    return ev


def event_recall_ci(yt, yp, thr, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    true_ev = find_events(np.asarray(yt) >= thr)
    if not true_ev:
        return None, None
    pred_ev = find_events(np.asarray(yp) >= thr)
    hits = np.array([any(ps < te and ts < pe for ps, pe in pred_ev) for ts, te in true_ev], dtype=float)
    n = len(hits)
    if n < 5:
        return float(hits.mean()), None
    vals = [hits[rng.integers(0, n, n)].mean() for _ in range(n_boot)]
    return float(hits.mean()), (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def accum_dirs():
    out = []
    for base in (Path(os.environ.get("SWX_DATA", "")), Path("data")):
        if not base:
            continue
        d = base / "live" / "accum"
        if d.exists() and list(d.glob("*")):
            out.append(d)
    return out


def read_accum_any(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    for c in (path.with_suffix(".parquet"), path):
        if not c.exists():
            continue
        for reader in (("parquet", lambda p: pd.read_parquet(p, engine="pyarrow")),
                       ("pickle", lambda p: pd.read_pickle(p))):
            try:
                return reader[1](c)
            except Exception:
                continue
    return None


def kp_est_hourly(accum_dirs_list):
    ser = None
    for d in accum_dirs_list:
        for p in sorted(d.glob("kp_est.*")):
            if p.suffix not in (".parquet", ".pkl"):
                continue
            df = read_accum_any(p)
            if isinstance(df, pd.DataFrame) and "Kp" in df.columns:
                s = df["Kp"].resample("1h").max()
                ser = s if ser is None else ser.combine_first(s)
    if ser is None:
        return None
    ser = ser.sort_index()
    if ser.index.tz is not None:
        ser.index = ser.index.tz_convert(None)
    return ser


def gfz_series():
    p = Path(os.environ.get("SWX_DATA", "data")) / "gfz" / "Kp_ap_Ap_SN_F107_since_1932.txt"
    if not p.exists():
        return None
    rows = []
    for line in p.read_text(errors="replace").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        try:
            y, m, d = int(parts[0]), int(parts[1]), int(parts[2])
        except (ValueError, IndexError):
            continue
        vals = []
        for tok in parts[3:]:
            try:
                vals.append(float(tok))
            except ValueError:
                break
        kp8 = [v for v in vals if 0.0 <= v <= 9.333][:8]
        if len(kp8) < 8:
            continue
        base = pd.Timestamp(y, m, d)
        for i, v in enumerate(kp8):
            rows.append((base + pd.Timedelta(hours=3 * i), v))
    if not rows:
        return None
    s = pd.Series(dict(rows)).sort_index()
    return s[~s.index.duplicated(keep="last")]


def wind_gap_crosses(lo_ts, hi_ts):
    return not (hi_ts <= WIND_GAP[0] or lo_ts >= WIND_GAP[1])


def truth_at(kp_est, gfz_s, omni_kp, ts):
    if kp_est is not None:
        hit = kp_est.get(ts, None)
        if isinstance(hit, (int, float)) and 0 <= hit <= 9:
            return float(hit), "kp_est"
    if gfz_s is not None:
        try:
            hit = float(gfz_s.get(ts, np.nan))
            if 0 <= hit <= 9:
                return hit, "gfz"
        except (TypeError, ValueError):
            pass
    if omni_kp is not None and ts in omni_kp.index:
        hit = omni_kp.get(ts)
        if isinstance(hit, (int, float)) and 0 <= hit <= 9:
            return float(hit), "omni"
    return None, None


def metrics_block(yt, yp):
    yt = np.asarray(yt, dtype=float)
    yp = snap(yp)
    err = np.abs(yp - yt)
    out = {"n": int(len(yt)), "mae": float(err.mean()),
           "acc05": float((err <= 0.5).mean() * 100),
           "acc15": float((err <= TOLERANCE).mean() * 100),
           "bias": float((yp - yt).mean()),
           "class_acc": float((to_class(yt) == to_class(yp)).mean() * 100)}
    for thr, key in ((STORM_KP, "g1"), (STRONG_KP, "g3")):
        rec, ci = event_recall_ci(yt, yp, thr)
        out[key + "_event_recall"] = None if rec is None else round(rec * 100, 1)
        out[key + "_recall_ci95"] = None if ci is None else [round(v * 100, 1) for v in ci]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="40 точек — смоук")
    ap.add_argument("--every", type=int, default=3, help="шаг по точкам, ч (default 3)")
    ap.add_argument("--max-points", type=int, default=400)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    acc = accum_dirs()
    meta = {"live_frame_error": None}
    frame = None
    try:
        frame, meta = build_live_frame(range(2014, 2027))
    except Exception as e:
        meta["live_frame_error"] = f"{type(e).__name__}: {e}"

    report = {"status": "ok", "ts_utc": datetime.now(timezone.utc).isoformat(),
              "accum_dirs_found": [str(d) for d in acc], "coverage": meta,
              "wind_gap_note": ("контекст пересекает дыру OMNI->RTSW 05-17.11.2026; "
                                "точки с дырой в контексте не входят в оценку"),
              "notes": [], "per_horizon": {}}
    OUT.parent.mkdir(parents=True, exist_ok=True)

    if frame is None or len(frame) == 0:
        report["status"] = "live_frame_failed"
        report["notes"].append("build_live_frame упал — collect_live (tz-фикс) / accum-путь")
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    kp_est = kp_est_hourly(acc) if acc else None
    gfz_s = gfz_series()
    omni = None
    try:
        from swxlib.dataset import build_kp_dataset
        omni_df = build_kp_dataset(range(2014, 2027), horizons=(3,), lags=None)
        omni = omni_df["kp"]
    except Exception:
        omni = None
    if kp_est is None and gfz_s is None and omni is None:
        report["status"] = "no_truth"
        report["notes"].append("нет правды (kp_est.parquet/pkl / gfz / omni) — запусти collect_live")
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    pos_all = np.arange(len(frame))
    mask = np.asarray(frame.index >= START, dtype=bool)
    pos = pos_all[mask]
    pos = pos[pos >= CONTEXT]
    pos = pos[~np.array([wind_gap_crosses(frame.index[p - CONTEXT], frame.index[p + 24]) for p in pos], dtype=bool)]
    pos = pos[::args.every]
    if len(pos) > args.max_points:
        pos = pos[:args.max_points]
    if args.quick and len(pos) > 40:
        pos = pos[:40]

    print(f"точек оценки: {len(pos)} (every={args.every}h, дыра контекста исключена, "
          f"truth: {'kp_est' if kp_est is not None else 'gfz/omni'})")

    yt, yp = {h: [] for h in HORIZONS}, {h: [] for h in HORIZONS}
    truth_src = {str(h): [] for h in HORIZONS}
    skipped = 0
    for p in pos:
        ts = frame.index[p]
        try:
            fc = forecast_kp(ts, frame=frame)
        except Exception:
            skipped += 1
            continue
        for h in HORIZONS:
            t_ts = ts + pd.Timedelta(hours=h)
            tv, src = truth_at(kp_est, gfz_s, omni, t_ts)
            if tv is None:
                continue
            yt[h].append(tv)
            yp[h].append(fc["horizons"][str(h)]["kp"])
            truth_src[str(h)].append(src)

    n_total = sum(len(v) for v in yt.values())
    if n_total < MIN_POINTS and not args.quick:
        report["status"] = "мало данных"
        report["notes"].append(f"точек после фильтрации {n_total} < {MIN_POINTS} — метрики не считаем")
    else:
        report["per_horizon"] = {str(h): metrics_block(yt[h], yp[h]) for h in HORIZONS if len(yt[h]) >= 10}
        report["truth_source_share"] = {
            str(h): {str(k): round(float(v), 2) for k, v in
                     pd.Series(truth_src[str(h)]).value_counts(normalize=True).items()}
            for h in HORIZONS if truth_src[str(h)]
        }
    report["skipped_points"] = skipped
    if not args.quick and len(pos) < MIN_POINTS // 2:
        report["notes"].append("точек мало — скорее всего tz/accum-путь: читай accum_dirs_found и live_frame_error")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
