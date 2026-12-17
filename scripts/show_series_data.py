r"""Карта данных: что собирается, куда ложится и что именно образует часовой ряд Kp.

Не метрики и не прогноз — provenance/покрытие. Печатает и пишет в JSON одно и то же:

  1. COLLECTED PRODUCTS — что качает download.py (config.LIVE_FILES / NCEI_* /
     omni/omni_min/ace/dscovr/solar1/donki/kp/dst) и путь артефакта (store).
  2. LIVE ACCUM — что реально накопил collect_live (rows/span/max_gap/columns по
     .pkl И .parquet, чтение tolerant; обе точки пути: data/live/accum и
     $SWX_DATA/live/accum).
  3. OMNI GRID по годам — файлы, строки, заполненность по каналам пер-колоночным
     порогом датасета (те же, что молча дропает build_kp_dataset), доля Kp>=5/>=7,
     max дыра; рядом старый единый порог 9999 (баг аудита 378/1113 часов).
  4. LIVE FRAME (не --quick) — coverage meta из build_live_frame.
  5. FEATURE TABLE — build_kp_dataset: строки/диапазон, горизонты, каналы keep
     vs drop по fill-гейту, лаги, NaN после dropna. --coupling: epsilon/newell.
  6. L1/CME — l1_hourly.pkl 2022->now, месяцы CDAW (признаки CME детектора G3+).

Запуск: py -3.13 scripts/show_series_data.py [--quick] [--frame] [--coupling]
Выход: data/plots/data_series_map.json + таблицы в stdout.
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

REPO = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("SWX_DATA", "")) if os.environ.get("SWX_DATA") else REPO / "data"
OUT = REPO / "data" / "plots" / "data_series_map.json"


def product_map():
    lines = []
    try:
        sys.path.insert(0, str(REPO))
        from swxlib.config import LIVE_FILES, NCEI_DAILY, NCEI_ANNUAL, GFZ_KP, SPDF, SPDF_HRO
        from swxlib.store import Store
        store = Store(str(DATA))
        for name, url in LIVE_FILES.items():
            lines.append(("live:" + name, url.replace("https://", ""), str(store.live(name))))
        for prod in NCEI_DAILY:
            d = DATA / "warehouse" / prod / "2025"
            lines.append(("ncei_daily:" + prod, "NCEI daily/" + prod, str(d) + "/<2025>"))
        for kind in NCEI_ANNUAL:
            lines.append(("ncei_annual:" + kind, "NCEI annual/" + kind, str(DATA / "annual" / kind)))
        lines.append(("omni_hourly", SPDF + "/omni2_<YYYY>.dat", str(DATA / "omni")))
        lines.append(("omni_1min", SPDF_HRO + "/monthly_1min/omni_min<YYYYMM>.asc", str(DATA / "omni_min")))
        lines.append(("gfz_kp", GFZ_KP.replace("https://", ""), str(DATA / "gfz" / "Kp_ap_Ap_SN_F107_since_1932.txt")))
        lines.append(("l1_dscovr", "umbra dscovr mag/wind *.nc", str(DATA / "warehouse" / "dscovr")))
        lines.append(("l1_ace", "umbra ace mag/swepam *.txt", str(DATA / "warehouse" / "ace")))
        lines.append(("l1_solar1", "RTSW SOLAR-1 json по дням", str(DATA / "warehouse" / "solar1")))
        lines.append(("cdaw_cme", "cdaw.gsfc.nasa.gov univYYYY_MM.html", str(DATA / "cdaw")))
        lines.append(("donki_cme", "DONKI CME/CMEAnalysis (DEMO_KEY без ключа)", str(DATA / "donki")))
        lines.append(("dst_kyoto", "Kyoto dst_realtime/provisional/final", str(DATA / "dst")))
    except Exception as e:
        lines.append(("config", f"не импортировался: {type(e).__name__}: {e}", ""))
    return lines


def read_accum_any(path: Path) -> tuple[int | None, str | None, str | None, list | None, float | None]:
    rows = cols = idx_min = idx_max = None
    max_gap = None
    for c in (path.with_suffix(".parquet"), path):
        if not c.exists():
            continue
        for reader in (("parquet", lambda p: pd.read_parquet(p, engine="pyarrow")),
                       ("pickle", lambda p: pd.read_pickle(p))):
            try:
                df = reader[1](c)
            except Exception:
                continue
            if not isinstance(df, pd.DataFrame):
                continue
            rows = len(df)
            cols = list(df.columns)
            if isinstance(df.index, pd.DatetimeIndex):
                idx_min, idx_max = str(df.index.min()), str(df.index.max())
                gaps = df.index.to_series().diff().dt.total_seconds() / 3600.0
                max_gap = float(gaps.max()) if len(gaps) else None
            return rows, cols, idx_min, idx_max, max_gap
    return None, None, None, None, None


def accum_report():
    found = []
    for base in (DATA, REPO / "data"):
        d = base / "live" / "accum"
        if not d.exists():
            continue
        for p in sorted(d.glob("*")):
            if p.suffix not in (".pkl", ".parquet"):
                continue
            rows, cols, idx_min, idx_max, max_gap = read_accum_any(p)
            if rows is None:
                found.append({"file": str(p.relative_to(REPO)), "error": "read failed (tolerant)"})
            else:
                found.append({"file": str(p.relative_to(REPO)), "rows": rows, "columns": cols,
                              "index_min": idx_min, "index_max": idx_max, "max_gap_h": max_gap})
    return found


OMNI_COLS = {
    "bt": (8, 900.0), "bx_gse": (12, 900.0), "by_gse": (13, 900.0),
    "bz_gsm": (16, 900.0), "density": (23, 900.0), "speed": (24, 9000.0),
    "kp10": (38, 900.0), "dst": (40, 9000.0),
}
STALE_FILL = 9999.0


def _clean(tok, limit):
    try:
        v = float(tok)
    except ValueError:
        return None
    return None if (v >= limit or v <= -limit) else v


def _omni_max_gap_hours(omni_dir, years):
    idx_all = []
    for y in years:
        p = omni_dir / f"omni2_{y}.dat"
        if not p.exists():
            continue
        for line in p.read_text(errors="ignore").splitlines():
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                yv, doy, h = int(parts[0]), int(parts[1]), int(parts[2])
            except ValueError:
                continue
            if 38 < len(parts) and _clean(parts[38], 900.0) is not None:
                idx_all.append(pd.Timestamp(yv, 1, 1) + pd.Timedelta(days=doy - 1, hours=h))
    if len(idx_all) < 2:
        return None
    idx_all = sorted(set(idx_all))
    gaps = np.diff(np.array(idx_all, dtype="datetime64[ms]").astype("float64")) / 3600000.0
    return float(gaps.max())


def _stale_vs_dataset(omni_dir, years):
    examples, same = {}, True
    for c, (idx, lim) in (("bz_gsm", (16, 900.0)), ("density", (23, 900.0))):
        stale_ok = dataset_ok = n = 0
        for y in years:
            p = omni_dir / f"omni2_{y}.dat"
            if not p.exists():
                continue
            for line in p.read_text(errors="ignore").splitlines():
                parts = line.split()
                if len(parts) < 42 or idx >= len(parts):
                    continue
                try:
                    int(parts[0])
                except ValueError:
                    continue
                n += 1
                if _clean(parts[idx], STALE_FILL) is not None:
                    stale_ok += 1
                if _clean(parts[idx], lim) is not None:
                    dataset_ok += 1
        ex = {"rows_checked": n, "valid_under_stale_9999": stale_ok,
              "valid_under_dataset_threshold": dataset_ok, "diff_rows": dataset_ok - stale_ok}
        if dataset_ok != stale_ok:
            same = False
        examples[c] = ex
    return {"same": same, "examples": examples}


def omni_years():
    omni_dir = DATA / "omni"
    years = []
    for p in sorted(omni_dir.glob("omni2_????.dat")):
        try:
            years.append(int(p.name[6:10]))
        except ValueError:
            continue
    if not years:
        return {"error": "нет data/omni/omni2_YYYY.dat — сначала swx_download.py (--products omni)"}
    per_year, total_per_col, total_rows, kp_all = {}, {c: 0 for c in OMNI_COLS}, 0, []
    for y in years:
        p = omni_dir / f"omni2_{y}.dat"
        counts, kp_vals, n = {c: 0 for c in OMNI_COLS}, [], 0
        for line in p.read_text(errors="ignore").splitlines():
            parts = line.split()
            if len(parts) < 42:
                continue
            try:
                int(parts[0]), int(parts[1]), int(parts[2])
            except ValueError:
                continue
            n += 1
            for c, (idx, lim) in OMNI_COLS.items():
                if idx < len(parts) and _clean(parts[idx], lim) is not None:
                    counts[c] += 1
            v = _clean(parts[38], 900.0)
            if v is not None:
                kp_vals.append(v / 10.0)
        per_year[str(y)] = {"rows": n,
                            "fill_pct": {c: round(counts[c] * 100.0 / max(n, 1), 2) for c in OMNI_COLS},
                            "kp_ge5_pct": round(sum(k >= 5 for k in kp_vals) * 100.0 / max(len(kp_vals), 1), 2),
                            "kp_ge7_pct": round(sum(k >= 7 for k in kp_vals) * 100.0 / max(len(kp_vals), 1), 3)}
        for c in OMNI_COLS:
            total_per_col[c] += counts[c]
        total_rows += n
        kp_all.extend(kp_vals)
    gap = _omni_max_gap_hours(omni_dir, years)
    stale = _stale_vs_dataset(omni_dir, years)
    return {"years": years, "total_rows": total_rows, "per_year": per_year,
            "fill_per_column_dataset_threshold": {c: round(total_per_col[c] * 100.0 / max(total_rows, 1), 2) for c in OMNI_COLS},
            "stale_9999_vs_dataset_same": stale["same"], "stale_vs_dataset_examples": stale["examples"],
            "max_gap_hours": gap,
            "note": "dataset дропает колонки <95% и строки с NaN в целях/признаках; 378 ч Bz=999.9 и 1113 ч Np=999.9 старый порог пропускал (§10.0)"}


def live_frame_report(allow_network):
    try:
        sys.path.insert(0, str(REPO))
        from swxlib.live_context import build_live_frame
    except Exception as e:
        return {"error": f"live_context не импортировался: {type(e).__name__}: {e}"}
    if not allow_network:
        return {"skipped": "--frame не задан (build_live_frame тянет GFZ по сети)"}
    try:
        frame, meta = build_live_frame(range(2014, 2027))
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    rows = len(frame)
    cols = list(frame.columns)
    tail_rows = kp_nan_tail = None
    if rows:
        tail = frame.index[frame.index > pd.Timestamp("2025-12-31")]
        tail_rows = int(len(tail))
        if "kp" in frame.columns:
            kp_nan_tail = int(tail.isna().sum()) if len(tail) else 0
    return {"rows": rows, "columns": cols, "coverage_meta": {k: str(v) for k, v in meta.items()},
            "tail_rows_beyond_omni": tail_rows, "kp_nan_in_live_tail": kp_nan_tail,
            "dst_in_live_tail_note": "dst в live-хвосте отсутствует (§10.13): df['dst'] = omni['dst'] — из RTSW dst не живёт"}


def feature_table(with_coupling):
    try:
        sys.path.insert(0, str(REPO))
        from swxlib.dataset import build_kp_dataset
    except Exception as e:
        return {"error": f"swxlib.dataset не импортировался: {type(e).__name__}: {e}"}
    try:
        df = build_kp_dataset(range(2014, 2027), horizons=(3, 6, 10, 24), lags=range(0, 25),
                              with_coupling=with_coupling)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    n = len(df)
    target_cols = [c for c in df.columns if c.startswith("kp_t")]
    cov_cols = [c for c in df.columns if not c.startswith("kp_t") and c != "kp"]
    lag_cols = [c for c in cov_cols if "_lag" in c]
    example = None
    if n:
        row = df.iloc[n // 2]
        example = {c: (None if pd.isna(row[c]) else float(row[c]))
                   for c in (["kp", "bz_gsm", "speed", "density"] + (["epsilon", "newell"] if "epsilon" in df.columns else []))}
    return {"rows": n, "time_span": [str(df.index.min()), str(df.index.max())],
            "horizons": target_cols, "covariate_channels_kept": [c for c in cov_cols if "_lag" not in c],
            "lag_features": len(lag_cols), "features_total": len(cov_cols), "example_row_mid": example,
            "nan_after_dropna": int(df.isna().sum().sum()),
            "note": "build_kp_dataset сам печатает 'drop (<95% fill): ...' — сверяй с fill% из таблицы 3"}


def l1_and_cdaw():
    out = {"l1_hourly": None, "cdaw_months": None}
    p = DATA / "warehouse" / "l1_hourly.pkl"
    if p.exists():
        try:
            df = pd.read_pickle(p)
            out["l1_hourly"] = {"rows": len(df), "columns": list(df.columns),
                                "span": [str(df.index.min()), str(df.index.max())]}
        except Exception as e:
            out["l1_hourly"] = {"error": f"{type(e).__name__}: {e}"}
    cdaw = DATA / "cdaw"
    if cdaw.exists():
        out["cdaw_months"] = len(list(cdaw.glob("univ*.html")))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="без сети: accum + продукты + omni + датасет")
    ap.add_argument("--frame", action="store_true", help="+ build_live_frame (сеть: GFZ)")
    ap.add_argument("--coupling", action="store_true", help="+ epsilon/newell в таблицу признаков")
    args = ap.parse_args()

    report = {"ts_utc": datetime.now(timezone.utc).isoformat(), "data_root": str(DATA),
              "1_collected_products": product_map(), "2_live_accum": accum_report(),
              "3_omni_grid": omni_years(),
              "5_feature_table": feature_table(args.coupling),
              "6_l1_and_cdaw": l1_and_cdaw()}
    if not args.quick:
        report["4_live_frame"] = live_frame_report(args.frame)
    else:
        report["4_live_frame"] = {"skipped": "--quick"}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n=== 1. COLLECTED PRODUCTS (что качается -> путь артефакта) ===")
    for row in report["1_collected_products"]:
        print(f"  {row[0]:24s} {row[1][:60]}")
        if row[2]:
            print("    ->", row[2])

    print("\n=== 2. LIVE ACCUM (что реально накопил collect_live: pkl+parquet, tolerant) ===")
    empty = True
    for r in report["2_live_accum"]:
        empty = False
        if "error" in r:
            print(f"  {r['file']}: ERROR {r['error']}")
        else:
            print(f"  {r['file']}: rows={r['rows']} {r['index_min']}..{r['index_max']} max_gap={r['max_gap_h']}h cols={r['columns']}")
    if empty:
        print("  data/live/accum пуст (нет .pkl/.parquet) — collect_live не писал или путь не тот (SWX_DATA?)")

    o = report["3_omni_grid"]
    if "error" in o:
        print("\n=== 3. OMNI GRID ===\n  " + o["error"])
    else:
        print(f"\n=== 3. OMNI GRID: {o['total_rows']} строк, {len(o['years'])} лет, max дыра {o['max_gap_hours']} ч ===")
        print("  fill% по каналам (порог датасета 900/9000 — тот, что молча дропает build_kp_dataset):")
        for c, v in o["fill_per_column_dataset_threshold"].items():
            print(f"    {c:10s} {v:6.2f}%")
        print("  расхождения со старым порогом 9999 (баг аудита: 999.9 считался валидным):")
        for c, ex in o["stale_vs_dataset_examples"].items():
            if ex["diff_rows"]:
                print(f"    {c}: старый={ex['valid_under_stale_9999']} датасет={ex['valid_under_dataset_threshold']} РАЗНИЦА={ex['diff_rows']} строк (378 ч Bz=999.9 / 1113 ч Np=999.9)")
        for y, r in sorted(o["per_year"].items()):
            print(f"  {y}: {r['rows']} строк, Kp>=5 {r['kp_ge5_pct']}%, Kp>=7 {r['kp_ge7_pct']}%")

    fr = report.get("4_live_frame")
    if isinstance(fr, dict):
        if "error" in fr:
            print("\n=== 4. LIVE FRAME ===\n  ERROR:", fr["error"])
        elif "skipped" not in fr:
            print(f"\n=== 4. LIVE FRAME: {fr['rows']} строк, колонки {fr['columns']} ===")
            print("  coverage:", fr["coverage_meta"])

    f = report["5_feature_table"]
    if "error" in f:
        print("\n=== 5. FEATURE TABLE ===\n  " + f["error"])
    else:
        print(f"\n=== 5. FEATURE TABLE: {f['rows']} строк, {f['features_total']} признаков, "
              f"горизонты {len(f['horizons'])}, лаги {f['lag_features']} ===")
        print("  каналы:", ", ".join(f["covariate_channels_kept"]))
        if f["example_row_mid"]:
            print("  пример (середина ряда):", f["example_row_mid"])
        print("  NaN после dropna:", f["nan_after_dropna"])

    c = report["6_l1_and_cdaw"]
    print("\n=== 6. L1/CME ===")
    print("  l1_hourly:", c["l1_hourly"] or "нет файла (eval_l1_archive строит сам)")
    print(f"  cdaw месяцев: {c['cdaw_months'] or 0} (признаки CME для детектора G3+)")

    print(f"\nсохранено {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
