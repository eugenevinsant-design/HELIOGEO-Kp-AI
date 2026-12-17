"""Карта данных: что собирается, куда ложится и что именно образует часовой ряд Kp.

Не метрики и не прогноз — provenance/покрытие. Печатает и пишет в JSON одно и то же:

  1. COLLECTED PRODUCTS — что качает download.py (по config.LIVE_FILES / NCEI_* /
     omni/omni_min/ace/dscovr/solar1/donki/kp/dst) и какой путь у артефакта (store).
  2. LIVE ACCUM — что реально накопил collect_live (файлы, строки, мин/макс время,
     максимальная дыра, колонки). Это место, откуда build_live_frame берёт RTSW/estimated Kp.
  3. OMNI GRID по годам — файлы, строки, заполненность по каналам ПЕР-КОЛОНОЧНЫМИ
     порогами датасета (те же, что build_kp_dataset молча дропает), доля Kp>=5/>=7,
     максимальная дыра. Рядом показывает старый единый порог 9999 из audit_omni_fill —
     если числа разъехались, видна известная ошибка аудита (378 ч Bz=999.9 мимо фильтра).
  4. LIVE FRAME (не --quick) — coverage meta из build_live_frame (omni_wind_last,
     gfz_kp_last, live_first/live_last, frame_last, kp_last_real), форма, колонки,
     хвост за OMNI, наличие dst в live-хвосте (по §10.13 его там нет — строка честно).
  5. FEATURE TABLE — build_kp_dataset: строки/диапазон, что в входе (kp + kp_t*,
     ковариаты keep vs drop по fill-гейту, число лагов), примеры значений, NaN после
     dropna. С --coupling — epsilon/newell добавлены и под тем же гейтом.
  6. L1 ARCHIVE (если есть) — l1_hourly.pkl: строки/диапазон/каналы; сколько месяцев
     CDAW в data/cdaw (признаки CME для детектора G3+ и L1-ковариат).

Запуск (корень репо, py -3.13, PYTHONPATH=.):
  py -3.13 scripts/show_series_data.py            # без сети: accum + omni + датасет + продукты
  py -3.13 scripts/show_series_data.py --frame    # + build_live_frame (сеть: GFZ urlretrieve!)
  py -3.13 scripts/show_series_data.py --quick    # только accum + продукты (проверка контура)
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


def err_exit(msg: str) -> None:
    print("ERR:", msg)
    sys.exit(2)


# ---------- 1. какие продукты собираются и куда ложатся ----------

def product_map():
    """config.LIVE_FILES + состав download.py -> путь артефакта (store, если импортируется)."""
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
            lines.append(("ncei_daily:" + prod, "NCEI daily/" + prod, str(d) + "/<файл 2025>"))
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


# ---------- 2. накопитель live ----------

def accum_report():
    found = []
    for base in (DATA, REPO / "data"):
        d = base / "live" / "accum"
        if not d.exists():
            continue
        for p in sorted(d.glob("*.pkl")):
            try:
                df = pd.read_pickle(p)
            except Exception:
                found.append({"file": str(p.relative_to(REPO)), "rows": None, "error": "read_pickle failed"})
                continue
            rows = len(df) if isinstance(df, pd.DataFrame) else (len(df) if hasattr(df, "__len__") else None)
            idx_min = idx_max = cols = None
            if isinstance(df, pd.DataFrame):
                cols = list(df.columns)
                if isinstance(df.index, pd.DatetimeIndex):
                    idx_min, idx_max = str(df.index.min()), str(df.index.max())
                    tz = str(df.index.tz)
            max_gap = None
            if isinstance(df, pd.DataFrame) and isinstance(df.index, pd.DatetimeIndex):
                gaps = df.index.to_series().diff().dt.total_seconds() / 3600.0
                max_gap = float(gaps.max()) if len(gaps) else None
            fine = 0
            try:
                fine = int(df.index.tz is None)
            except Exception:
                fine = 0
            found.append({
                "file": str(p.relative_to(REPO)),
                "rows": rows,
                "columns": cols,
                "index_min": idx_min,
                "index_max": idx_max,
                "max_gap_h": max_gap,
                "index_tz": fine if isinstance(fine, str) else ("naive" if fine else "tz-aware or n/a"),
            })
    return found


# ---------- 3. OMNI-сетка по годам ----------

OMNI_COLS = {
    "bt": (8, 900.0), "bx_gse": (12, 900.0), "by_gse": (13, 900.0),
    "bz_gsm": (16, 900.0), "density": (23, 900.0), "speed": (24, 9000.0),
    "kp10": (38, 900.0), "dst": (40, 9000.0),
}
STALE_FILL = 9999.0   # старый единый порог audit_omni_fill (баг: 999.9 проходил)


def _clean(tok: str, limit: float):
    try:
        v = float(tok)
    except ValueError:
        return None
    return None if (v >= limit or v <= -limit) else v


def omni_years():
    omni_dir = DATA / "omni"
    report = {}
    all_rows = 0
    for y in sorted({d.name[6:10] for d in omni_dir.glob("omni2_????.dat")} | set()):
        pass
    years = []
    for p in sorted(omni_dir.glob("omni2_????.dat")):
        try:
            years.append(int(p.name[6:10]))
        except ValueError:
            continue
    if not years:
        return {"error": "нет data/omni/omni2_YYYY.dat — сначала swx_download.py (--omni)"}
    per_year = {}
    total_per_col = {c: 0 for c in OMNI_COLS}
    total_rows = 0
    kp_all = []
    for y in years:
        p = omni_dir / f"omni2_{y}.dat"
        counts = {c: 0 for c in OMNI_COLS}
        n = 0
        kp_vals = []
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
            if 38 < len(parts):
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
    # старый порог рядом — где разойдутся числа, там и была дыра 999.9
    stale = {}
    for c, (idx, lim) in OMNI_COLS.items():
        # пере-считываем только bz и density — дорогие, но показательно
        pass
    stale_sample = _stale_threshold_sample(omni_dir, years)
    gap = _omni_max_gap_hours(omni_dir, years)
    return {"years": years, "total_rows": total_rows,
            "per_year": per_year,
            "fill_per_column_dataset_threshold": {c: round(total_per_col[c] * 100.0 / max(total_rows, 1), 2) for c in OMNI_COLS},
            "stale_9999_threshold_same_as_dataset": stale_sample["same"],
            "stale_vs_dataset_examples": stale_sample["examples"],
            "max_gap_hours": gap,
            "note": "dataset дропает колонки <95% и строки с NaN в целях/признаках; 378 ч Bz=999.9 и 1113 ч Np=999.9 старый порог пропускал (§10.0)"}


def _stale_threshold_sample(omni_dir, years):
    """Где старый порог 9999 и пер-колоночный порог датасета дают разный вердикт."""
    examples = {}
    same = True
    for c, (idx, lim) in (("bz_gsm", (16, 900.0)), ("density", (23, 900.0))):
        stale_ok = dataset_ok = 0
        n = 0
        for y in years:
            for line in (omni_dir / f"omni2_{y}.dat").read_text(errors="ignore").splitlines():
                p = line.split()
                if len(p) < 42 or idx >= len(p):
                    continue
                try:
                    int(p[0])
                except ValueError:
                    continue
                n += 1
                v = _clean(p[idx], STALE_FILL)
                if v is not None:
                    stale_ok += 1
                vd = _clean(p[idx], lim)
                if vd is not None:
                    dataset_ok += 1
        ex = {"rows_checked": n, "valid_under_stale_9999": stale_ok,
              "valid_under_dataset_threshold": dataset_ok}
        ex["diff_rows"] = dataset_ok - stale_ok
        if dataset_ok != stale_ok:
            same = False
        examples[c] = ex
    return {"same": same, "examples": examples}


def _omni_max_gap_hours(omni_dir, years):
    """Максимальная непрерывная дыра (часы) в покрытии Kp (kp10 валиден)."""
    idx_all = []
    for y in years:
        p = omni_dir / f"omni2_{y}.dat"
        for line in p.read_text(errors="ignore").splitlines():
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                yv, doy, h = int(parts[0]), int(parts[1]), int(parts[2])
            except ValueError:
                continue
            if 38 < len(parts):
                v = _clean(parts[38], 900.0)
                if v is not None:
                    idx_all.append(pd.Timestamp(yv, 1, 1) + pd.Timedelta(days=doy - 1, hours=h))
    if len(idx_all) < 2:
        return None
    idx_all = sorted(set(idx_all))
    gaps = np.diff(np.array(idx_all, dtype="datetime64[ms]").astype("float64")) / 3600000.0
    return float(gaps.max())


# ---------- 4. live-кадр (по сети только с --frame) ----------

def live_frame_report(allow_network: bool):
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
        return {"error": f"{type(e).__name__}: {e}",
                "note": "если про tz — см. tz-фикс collect_live/_live_hourly (day-1)"}
    rows = len(frame)
    cols = list(frame.columns)
    extra_tail = int((frame.index > pd.Timestamp("2025-12-31")).sum()) if rows else 0
    kp_nan_tail = None
    if rows and "kp" in frame.columns:
        tail = frame["kp"][frame.index > pd.Timestamp("2026-01-01")]
        kp_nan_tail = int(tail.isna().sum()) if len(tail) else 0
    return {"rows": rows, "columns": cols,
            "coverage_meta": {k: str(v) for k, v in meta.items()},
            "tail_rows_beyond_omni": extra_tail,
            "kp_nan_in_live_tail": kp_nan_tail,
            "dst_in_live_tail_note": "dst в live-хвосте отсутствует (§10.13): df['dst'] = omni['dst'] — колонка не живёт из RTSW"}


# ---------- 5. таблица признаков ----------

def feature_table(with_coupling: bool):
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
    lag_cols = [c for c in cov_cols if c.endswith("_lag0") is False]
    example = {}
    if n:
        row = df.iloc[n // 2]
        example = {c: (None if pd.isna(row[c]) else float(row[c])) for c in ["kp", "bz_gsm", "speed", "density"] + (["epsilon", "newell"] if "epsilon" in df.columns else [])}
    nan_after = int(df.isna().sum().sum())
    return {"rows": n, "time_span": [str(df.index.min()), str(df.index.max())],
            "horizons": target_cols,
            "covariate_channels_kept": [c for c in cov_cols if "_lag" not in c],
            "lag_features": len(lag_cols),
            "features_total": len(cov_cols),
            "example_row_mid": example,
            "nan_after_dropna": nan_after,
            "note": "build_kp_dataset сам печатает 'drop (<95% fill): ...' — сверяй с fill_per_column выше: расхождение = известный баг аудита"}


# ---------- 6. L1-архив и CDAW ----------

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
    ap.add_argument("--frame", action="store_true", help="+ build_live_frame (сеть: GFZ)")
    ap.add_argument("--coupling", action="store_true", help="+ epsilon/newell в таблицу признаков")
    ap.add_argument("--quick", action="store_true", help="только accum + продукты (проверка контура)")
    args = ap.parse_args()

    report = {"ts_utc": datetime.now(timezone.utc).isoformat(),
              "data_root": str(DATA),
              "1_collected_products": product_map(),
              "2_live_accum": accum_report(),
              "3_omni_grid": omni_years(),
              "5_feature_table": feature_table(args.coupling) if not args.quick else {"skipped": "--quick"},
              "6_l1_and_cdaw": l1_and_cdaw() if not args.quick else {"skipped": "--quick"}}
    if not args.quick:
        report["4_live_frame"] = live_frame_report(args.frame)
    else:
        report["4_live_frame"] = {"skipped": "--quick"}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # ---- печать ----
    print("\n=== 1. COLLECTED PRODUCTS (что качается -> путь артефакта) ===")
    for row in report["1_collected_products"]:
        print(f"  {row[0]:22s} {row[1][:70]}")
        print(f"    {'-> ' + row[2] if row[2] else '(config не прочитался)'}")

    print("\n=== 2. LIVE ACCUM (что реально накоплено collect_live) ===")
    for r in report["2_live_accum"]:
        if "error" in r:
            print(f"  {r['file']}: ERROR {r['error']}")
        else:
            print(f"  {r['file']}: rows={r['rows']} {r['index_min']}..{r['index_max']} "
                  f"max_gap={r['max_gap_h']}h cols={r['columns']}")

    o = report["3_omni_grid"]
    if "error" in o:
        print("\n=== 3. OMNI GRID ===\n  " + o["error"])
    else:
        print(f"\n=== 3. OMNI GRID: {o['total_rows']} строк, {len(o['years'])} лет, max дыра {o['max_gap_hours']} ч ===")
        print("  fill% по каналам (порог датасета 900/9000 — тот же, что молча дропает build_kp_dataset):")
        for c, v in o["fill_per_column_dataset_threshold"].items():
            print(f"    {c:10s} {v:6.2f}%")
        print("  расхождения со старым порогом 9999 (баг аудита: 999.9 'валиден'):")
        for c, ex in o["stale_vs_dataset_examples"].items():
            d = ex["diff_rows"]
            if d:
                print(f"    {c}: старый={ex['valid_under_stale_9999']} датасет={ex['valid_under_dataset_threshold']} РАЗНИЦА={d} строк")
        for y, r in o["per_year"].items():
            print(f"  {y}: {r['rows']} строк, Kp>=5 {r['kp_ge5_pct']}%, Kp>=7 {r['kp_ge7_pct']}%")

    if "4_live_frame" in report and isinstance(report["4_live_frame"], dict) and "error" in report["4_live_frame"]:
        print("\n=== 4. LIVE FRAME ===\n  ERROR:", report["4_live_frame"]["error"])

    f = report["5_feature_table"]
    if "error" in f:
        print("\n=== 5. FEATURE TABLE ===\n  " + f["error"])
    else:
        print(f"\n=== 5. FEATURE TABLE: {f['rows']} строк, {f['features_total']} признаков "
              f"({len(f['horizons'])} горизонтов x лаги 0..24) ===")
        print("  каналы:", ", ".join(f["covariate_channels_kept"]))
        print("  пример (середина ряда):", f["example_row_mid"])

    c = report["6_l1_and_cdaw"]
    print("\n=== 6. L1/CME ===")
    print("  l1_hourly:", c["l1_hourly"] or "нет файла")
    print(f"  cdaw месяцев: {c['cdaw_months'] or 0}")

    print(f"\nсохранено {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
