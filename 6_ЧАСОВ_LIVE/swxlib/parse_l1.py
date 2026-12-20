"""Ветер в L1 - ACE / DSCOVR / SOLAR-1 L1 ."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from . import parse


def _ok_status(s) -> bool:
    try:
        return int(s) == 0
    except (TypeError, ValueError):
        return False


def parse_ace_mag(text: str, window=None) -> list[dict]:
    lo, hi = window if window else (None, None)
    rows = []
    for line in (text or "").splitlines():
        if not line or line[0] in "#:":
            continue
        p = line.split()
        if len(p) < 12:
            continue
        try:
            t = datetime(int(p[0]), int(p[1]), int(p[2]), int(p[3].zfill(4)[:2]), int(p[3].zfill(4)[2:]), tzinfo=timezone.utc)
        except ValueError:
            continue
        if lo and t < lo:
            continue
        if hi and t > hi:
            continue
        if not _ok_status(p[6]):
            continue
        rows.append(
            {
                "time": t,
                "bx_gsm": parse._num(p[7]),
                "by_gsm": parse._num(p[8]),
                "bz_gsm": parse._num(p[9]),
                "bt": parse._num(p[10]),
                "bx_gse": parse._num(p[7]),
                "by_gse": parse._num(p[8]),
                "spacecraft": "ACE",
            }
        )
    return rows


def parse_ace_swepam(text: str, window=None) -> list[dict]:
    lo, hi = window if window else (None, None)
    rows = []
    for line in (text or "").splitlines():
        if not line or line[0] in "#:":
            continue
        p = line.split()
        if len(p) < 10:
            continue
        try:
            t = datetime(int(p[0]), int(p[1]), int(p[2]), int(p[3].zfill(4)[:2]), int(p[3].zfill(4)[2:]), tzinfo=timezone.utc)
        except ValueError:
            continue
        if lo and t < lo:
            continue
        if hi and t > hi:
            continue
        if not _ok_status(p[6]):
            continue
        rows.append(
            {
                "time": t,
                "density": parse._num(p[7]),
                "speed": parse._num(p[8]),
                "spacecraft": "ACE",
            }
        )
    return rows


def _nc3(path):
    from scipy.io import netcdf_file

    return netcdf_file(str(path), "r", mmap=False)


def _unix_ms(val) -> datetime | None:
    try:
        ms = float(val)
    except (TypeError, ValueError):
        return None
    if ms <= 0 or ms > 1e14:
        return None
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)


def parse_dscovr_nc(path: Path | str, kind: str, window=None) -> list[dict]:
    lo, hi = window if window else (None, None)
    try:
        f = _nc3(path)
    except Exception:
        return []
    try:
        times = f.variables["time"].data
        n = len(times)
        quality = f.variables["overall_quality"].data if "overall_quality" in f.variables else None
        fill = f.variables["fill_flag"].data if "fill_flag" in f.variables else None
        rows = []
        for i in range(n):
            if quality is not None and int(quality[i]) != 0:
                continue
            if fill is not None and int(fill[i]) != 0:
                continue
            t = _unix_ms(times[i])
            if t is None:
                continue
            if lo and t < lo:
                continue
            if hi and t > hi:
                continue
            rec = {"time": t, "spacecraft": "DSCOVR"}
            v = f.variables
            if kind == "mag":
                rec["bt"] = parse._num(v["bt"].data[i]) if "bt" in v else None
                rec["bz_gsm"] = parse._num(v["bz_gsm"].data[i]) if "bz_gsm" in v else None
                rec["bx_gse"] = parse._num(v["bx_gse"].data[i]) if "bx_gse" in v else None
                rec["by_gse"] = parse._num(v["by_gse"].data[i]) if "by_gse" in v else None
                rec["bx_gsm"] = parse._num(v["bx_gsm"].data[i]) if "bx_gsm" in v else None
                rec["by_gsm"] = parse._num(v["by_gsm"].data[i]) if "by_gsm" in v else None
            else:
                rec["speed"] = parse._num(v["proton_speed"].data[i]) if "proton_speed" in v else None
                rec["density"] = parse._num(v["proton_density"].data[i]) if "proton_density" in v else None
            rows.append(rec)
        return rows
    finally:
        f.close()


def parse_rtsw_source(rows, source: str, kind: str, window=None) -> list[dict]:
    lo, hi = window if window else (None, None)
    want = source.upper().replace("-", "").replace("_", "")
    out = []
    if not rows:
        return out
    start = 1 if rows and isinstance(rows[0], list) else 0
    for row in rows[start:]:
        if not isinstance(row, dict):
            continue
        src = str(row.get("source") or "").upper().replace("-", "").replace("_", "")
        if src != want:
            continue
        t = parse.parse_dt(row.get("time_tag") or row.get("time"))
        if t is None:
            continue
        if lo and t < lo:
            continue
        if hi and t > hi:
            continue
        rec = {"time": t, "spacecraft": source}
        if kind == "mag":
            rec["bt"] = parse._num(row.get("bt"))
            rec["bz_gsm"] = parse._num(row.get("bz_gsm") or row.get("Bz"))
            rec["bx_gse"] = parse._num(row.get("bx_gse") or row.get("bx_gsm"))
            rec["by_gse"] = parse._num(row.get("by_gse") or row.get("by_gsm"))
        else:
            rec["speed"] = parse._num(row.get("proton_speed") or row.get("speed"))
            rec["density"] = parse._num(row.get("proton_density") or row.get("density"))
        out.append(rec)
    return out


def merge_mag_wind(mag: list[dict], wind: list[dict]) -> list[dict]:
    """Attach plasma to nearest mag minute (same timestamp preferred)."""
    wmap = {r["time"]: r for r in wind if r.get("time")}
    out = []
    for m in mag:
        rec = dict(m)
        w = wmap.get(m.get("time"))
        if w:
            rec["speed"] = w.get("speed")
            rec["density"] = w.get("density")
        out.append(rec)
    if not mag and wind:
        return list(wind)
    return out


def summarize_l1(rows: list[dict], spacecraft: str) -> dict:
    base = parse.summarize_omni(
        [
            {
                "time": r["time"].isoformat() if hasattr(r.get("time"), "isoformat") else r.get("time"),
                "speed": r.get("speed"),
                "density": r.get("density"),
                "bt": r.get("bt"),
                "bz_gsm": r.get("bz_gsm"),
                "bx_gse": r.get("bx_gse"),
                "by_gse": r.get("by_gse"),
            }
            for r in rows
        ]
    )
    base["n_minutes"] = len(rows)
    base["spacecraft"] = spacecraft
    base["source"] = f"l1_{spacecraft.lower()}"
    return base
