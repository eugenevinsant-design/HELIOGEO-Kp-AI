"""Парсеры SWPC / DONKI / OMNI / GFZ / Kyoto files (2017–present)."""

from __future__ import annotations

import json
import math
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# small utils
# ---------------------------------------------------------------------------

_FILL = {
    "",
    "////",
    "****",
    "-1",
    "-1.0",
    "-1.00",
    "-999",
    "-999.9",
    "-1.00e+00",
    "-1.0e+05",
    "999.9",
    "9999",
    "9999.9",
    "99999",
    "99999.9",
    "99999.99",
    "999999.99",
    "9999999.",
}


def _clean(tok: str | None):
    if tok is None:
        return None
    s = str(tok).strip()
    if s.lower() in _FILL or s in _FILL:
        return None
    return s


def _num(tok: str | None):
    s = _clean(tok)
    if s is None:
        return None
    s = s.replace(",", "")
    try:
        if re.fullmatch(r"[+-]?\d+", s):
            return int(s)
        return float(s)
    except ValueError:
        return s


def _read(path: Path | None) -> str | None:
    if not path or not path.exists() or path.stat().st_size < 8:
        return None
    raw = path.read_bytes()
    for enc in ("utf-8", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _load_json(path: Path | None):
    text = _read(path)
    if not text:
        return None
    return json.loads(text)


def parse_dt(value, default_date: date | None = None) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    s = str(value).strip().replace("Z", "+00:00")
    if not s or s in ("////", "None"):
        return None
    try:
        if "T" in s:
            dt = datetime.fromisoformat(s)
        else:
            dt = datetime.fromisoformat(s.replace(" ", "T"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        pass
    if default_date and re.fullmatch(r"\d{4}", s):
        return datetime(
            default_date.year,
            default_date.month,
            default_date.day,
            int(s[:2]),
            int(s[2:]),
            tzinfo=timezone.utc,
        )
    return None


# ---------------------------------------------------------------------------
# SRS
# ---------------------------------------------------------------------------

_MAG_WORDS = (
    "Beta-Gamma-Delta",
    "Gamma-Delta",
    "Beta-Delta",
    "Beta-Gamma",
    "Alpha",
    "Beta",
    "Gamma",
    "Delta",
)


def parse_srs_text(text: str, observed: date | None = None) -> list[dict]:
    """Parse SWPC Solar Region Summary (stable since the 1990s)."""
    if not text:
        return []
    issued = None
    m = re.search(r":Issued:\s+(\d{4}\s+\w+\s+\d{1,2}\s+\d{4})", text)
    if m:
        issued = m.group(1)
    # Part I is the spotted-region table
    part = re.split(r"\nI[A.]?\.\s+H-alpha|\nII\.\s+Regions Due", text, maxsplit=1)[0]
    rows = []
    started = False
    for line in part.splitlines():
        if re.match(r"Nmbr\s+Location", line):
            started = True
            continue
        if not started:
            continue
        line = line.rstrip()
        if not line or line.startswith("#") or line.startswith(":"):
            continue
        if re.match(r"None\b", line, re.I):
            continue
        toks = line.split()
        if len(toks) < 7 or not toks[0].isdigit():
            continue
        mag = " ".join(toks[7:]) if len(toks) > 7 else None
        # Normalise "Beta-Gamma-Delta" vs "Beta Gamma Delta"
        if mag:
            compact = mag.replace(" ", "-")
            for word in _MAG_WORDS:
                if compact.lower() == word.lower() or mag.lower() == word.lower():
                    mag = word
                    break
            else:
                mag = compact
        area = _num(toks[3])
        rows.append(
            {
                "noaa": int(toks[0]),
                "location": toks[1],
                "carrington_lon": _num(toks[2]),
                "area": area,
                "mcintosh": toks[4],
                "extent": _num(toks[5]),
                "spots": _num(toks[6]),
                "magnetic": mag,
                "observed_date": observed.isoformat() if observed else None,
                "issued": issued,
            }
        )
    return rows


def attach_growth(today: list[dict], yesterday: list[dict] | None) -> list[dict]:
    prev = {r["noaa"]: r for r in (yesterday or [])}
    out = []
    for r in today:
        item = dict(r)
        p = prev.get(r["noaa"])
        if not p:
            item["growth"] = {
                "status": "new",
                "area_delta": None,
                "spots_delta": None,
                "mcintosh_change": None,
                "magnetic_change": None,
                "since": None,
            }
        else:
            ad = None
            sd = None
            if r.get("area") is not None and p.get("area") is not None:
                try:
                    ad = int(r["area"]) - int(p["area"])
                except (TypeError, ValueError):
                    ad = None
            if r.get("spots") is not None and p.get("spots") is not None:
                try:
                    sd = int(r["spots"]) - int(p["spots"])
                except (TypeError, ValueError):
                    sd = None
            item["growth"] = {
                "status": "continuing",
                "area_delta": ad,
                "spots_delta": sd,
                "mcintosh_change": (
                    None
                    if r.get("mcintosh") == p.get("mcintosh")
                    else f"{p.get('mcintosh')}->{r.get('mcintosh')}"
                ),
                "magnetic_change": (
                    None
                    if r.get("magnetic") == p.get("magnetic")
                    else f"{p.get('magnetic')}->{r.get('magnetic')}"
                ),
                "since": p.get("observed_date"),
            }
        out.append(item)
    return out


# ---------------------------------------------------------------------------
# Edited events
# ---------------------------------------------------------------------------

_EVENT_RE = re.compile(
    r"""
    ^(?P<event>\d{3,5})\s*
    (?P<flag>[+\-])?\s+
    (?P<begin>\d{4}|/{4})\s+
    (?P<max>\d{4}|/{4})\s+
    (?P<end>\d{4}|/{4})\s+
    (?P<obs>\S+)\s+
    (?P<q>\S+)\s+
    (?P<type>\S+)\s+
    (?P<locfrq>\S+)\s+
    (?P<rest>.*)$
    """,
    re.X,
)


def parse_events_text(text: str, day: date) -> list[dict]:
    """Parse SWPC YYYYMMDDevents.txt (column layout unchanged since ~1996)."""
    if not text:
        return []
    rows = []
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line or line[0] in "#:" or line.startswith("Event"):
            continue
        m = _EVENT_RE.match(line)
        if not m:
            continue
        rest = m.group("rest").strip()
        region = None
        particulars = rest
        rm = re.search(r"(\d{3,5})\s*$", rest)
        if rm:
            region = int(rm.group(1))
            particulars = rest[: rm.start()].strip()
        parts = particulars.split()
        rows.append(
            {
                "event": int(m.group("event")),
                "flag": m.group("flag") or "",
                "begin": _combine(day, m.group("begin")),
                "max": _combine(day, m.group("max")),
                "end": _combine(day, m.group("end")),
                "observatory": m.group("obs"),
                "quality": m.group("q"),
                "type": m.group("type"),
                "location_or_freq": m.group("locfrq"),
                "particulars": particulars or None,
                "particulars_tokens": parts,
                "region": region,
            }
        )
    return rows


def _combine(day: date, hhmm: str) -> str | None:
    if not hhmm or set(hhmm) == {"/"}:
        return None
    try:
        hh, mm = int(hhmm[:2]), int(hhmm[2:])
        # events that wrap past 24h are rare; keep clock as-is
        if hh >= 24:
            hh = 23
            mm = 59
        return datetime(day.year, day.month, day.day, hh, mm, tzinfo=timezone.utc).isoformat()
    except ValueError:
        return None


def parse_edited_events_json(data) -> list[dict]:
    if not data:
        return []
    rows = []
    for ev in data:
        rows.append(
            {
                "event": ev.get("bin") or ev.get("obsid"),
                "flag": (ev.get("status_text") or "").strip(),
                "begin": ev.get("begin_datetime"),
                "max": ev.get("max_datetime"),
                "end": ev.get("end_datetime"),
                "observatory": ev.get("observatory"),
                "quality": ev.get("quality"),
                "type": ev.get("type"),
                "location_or_freq": ev.get("location") or ev.get("frequency"),
                "particulars": ev.get("particulars1"),
                "particulars_tokens": [
                    ev.get(f"particulars{i}")
                    for i in range(1, 5)
                    if ev.get(f"particulars{i}")
                ],
                "region": ev.get("region"),
                "frequency": ev.get("frequency"),
            }
        )
    return rows


def flares_from_events(events: list[dict]) -> list[dict]:
    xras = [e for e in events if e.get("type") == "XRA"]
    radio = [e for e in events if e.get("type") in ("RSP", "RBR", "RNS")]
    out = []
    for fl in xras:
        cls = None
        toks = fl.get("particulars_tokens") or []
        if toks:
            cls = toks[0]
        elif fl.get("particulars"):
            cls = str(fl["particulars"]).split()[0]
        sigs = _radio_near(fl, radio)
        out.append(
            {
                "begin": fl.get("begin"),
                "max": fl.get("max"),
                "end": fl.get("end"),
                "class": cls,
                "ar": fl.get("region"),
                "location": fl.get("location_or_freq")
                if fl.get("location_or_freq") and "A" not in str(fl.get("location_or_freq"))
                else None,
                "radio": sigs,
                "observatory": fl.get("observatory"),
            }
        )
    out.sort(key=lambda r: r.get("max") or r.get("begin") or "")
    return out


def _radio_near(flare: dict, radio: list[dict]) -> list[str]:
    fb = parse_dt(flare.get("begin"))
    fe = parse_dt(flare.get("end")) or parse_dt(flare.get("max"))
    if not fb:
        return []
    if not fe:
        fe = fb + timedelta(hours=1)
    window_lo = fb - timedelta(minutes=20)
    window_hi = fe + timedelta(minutes=40)
    found = []
    for r in radio:
        rb = parse_dt(r.get("begin"))
        re_ = parse_dt(r.get("end")) or rb
        if not rb:
            continue
        if re_ < window_lo or rb > window_hi:
            continue
        if flare.get("region") and r.get("region") and flare["region"] != r["region"]:
            continue
        label = None
        toks = r.get("particulars_tokens") or []
        if toks:
            label = str(toks[0])
        elif r.get("particulars"):
            label = str(r["particulars"]).split()[0]
        if r.get("type") == "RBR" and r.get("location_or_freq"):
            label = f"RBR {r.get('location_or_freq')} {label or ''}".strip()
        if label:
            # keep spectral type token only (II, III, IV, VI, CTM...)
            core = label.split("/")[0].upper()
            if core not in found:
                found.append(core if core in {"I", "II", "III", "IV", "V", "VI", "CTM"} else label)
    return found


# ---------------------------------------------------------------------------
# DONKI CME
# ---------------------------------------------------------------------------

def parse_donki_cmes(cme_list, analyses) -> list[dict]:
    analyses = analyses or []
    by_id: dict[str, list] = {}
    for a in analyses:
        cid = a.get("associatedCMEID")
        if cid:
            by_id.setdefault(cid, []).append(a)

    out = []
    for cme in cme_list or []:
        cid = cme.get("activityID") or cme.get("catalog")
        anns = by_id.get(cme.get("activityID"), [])
        if not anns and cme.get("cmeAnalyses"):
            anns = cme["cmeAnalyses"]
        best = None
        for a in anns:
            if a.get("isMostAccurate"):
                best = a
                break
        if best is None and anns:
            best = anns[0]
        speed = width = half = lat = lon = typ = None
        catalog = None
        if best:
            speed = best.get("speed")
            half = best.get("halfAngle")
            if half is not None:
                try:
                    width = float(half) * 2.0
                except (TypeError, ValueError):
                    width = None
            lat = best.get("latitude")
            lon = best.get("longitude")
            typ = best.get("type")
            catalog = best.get("catalog")
        out.append(
            {
                "id": cme.get("activityID"),
                "time": cme.get("startTime"),
                "speed": speed,
                "width": width,
                "half_angle": half,
                "lat": lat,
                "lon": lon,
                "type": typ,
                "earth_directed": earth_directed(lat, lon, half),
                "catalog": catalog or (cme.get("catalog") if isinstance(cme.get("catalog"), str) else None),
                "source_location": cme.get("sourceLocation"),
                "active_region": _ar_from_donki(cme),
                "note": (best or {}).get("note") or cme.get("note"),
            }
        )
    out.sort(key=lambda r: r.get("time") or "")
    return out


def _ar_from_donki(cme) -> int | None:
    for key in ("activeRegionNum", "active_region"):
        v = cme.get(key)
        if v:
            try:
                return int(v)
            except (TypeError, ValueError):
                return None
    return None


def earth_directed(lat, lon, half_angle) -> bool | None:
    try:
        lon = float(lon)
        half = float(half_angle) if half_angle is not None else None
    except (TypeError, ValueError):
        return None
    if half is not None and half >= 60.0:
        return True
    from .config import EARTH_DIRECTED_LON_PAD, HALO_HALF_ANGLE  # noqa: F401 — pad used below

    pad = 15.0 if half is None else half + 15.0
    try:
        latf = abs(float(lat)) if lat is not None else 0.0
    except (TypeError, ValueError):
        latf = 0.0
    return abs(lon) <= pad and latf <= max(pad, 40.0)


# ---------------------------------------------------------------------------
# dayind / DPD particles
# ---------------------------------------------------------------------------

def parse_dayind(text: str) -> dict:
    out: dict = {}
    if not text:
        return out
    in_particles = False
    for line in text.splitlines():
        if line.startswith(":Particle_Data:"):
            in_particles = True
            continue
        if line.startswith(":"):
            in_particles = False
        if in_particles and not line.startswith("#") and line.strip():
            p = line.split()
            if len(p) >= 5:
                out["proton_fluence_gt1"] = _num(p[0])
                out["proton_fluence_gt10"] = _num(p[1])
                out["proton_fluence_gt100"] = _num(p[2])
                out["electron_fluence_gt08"] = _num(p[3])
                out["electron_fluence_gt2"] = _num(p[4])
            break
    planetary = False
    for line in text.splitlines():
        if "Planetary" in line:
            planetary = True
            continue
        if planetary and re.match(r"\s*\d", line):
            nums = re.findall(r"-?\d+\.\d+|-?\d+", line)
            if len(nums) >= 9:
                out["kp_planetary"] = [_num(x) for x in nums[-8:]]
                out["ap_planetary"] = _num(nums[-9])
            planetary = False
    return out


def parse_dpd_file(text: str) -> dict[date, dict]:
    """Yearly Daily Particle Data. Missing after 2020 Q1."""
    rows: dict[date, dict] = {}
    if not text:
        return rows
    for line in text.splitlines():
        if not re.match(r"\d{4}\s+\d{1,2}\s+\d{1,2}", line):
            continue
        p = line.split()
        try:
            d = date(int(p[0]), int(p[1]), int(p[2]))
        except ValueError:
            continue
        # columns: date, p>1, p>10, p>100, e>2, neutron
        rec = {}
        if len(p) > 3:
            rec["proton_fluence_gt1"] = _num(p[3])
        if len(p) > 4:
            rec["proton_fluence_gt10"] = _num(p[4])
        if len(p) > 5:
            rec["proton_fluence_gt100"] = _num(p[5])
        if len(p) > 6:
            rec["electron_fluence_gt2"] = _num(p[6])
        rows[d] = rec
    return rows


def parse_dgd_file(text: str) -> dict[date, dict]:
    rows: dict[date, dict] = {}
    if not text:
        return rows
    for line in text.splitlines():
        if not re.match(r"\d{4}\s+\d{1,2}\s+\d{1,2}", line):
            continue
        p = line.split()
        try:
            d = date(int(p[0]), int(p[1]), int(p[2]))
        except ValueError:
            continue
        # Fredericksburg A + 8K, College A + 8K, Planetary A + 8K
        if len(p) >= 30:
            ks = [ _num(x) for x in p[22:30] ]
            rows[d] = {"ap_planetary": _num(p[21]), "kp_planetary": ks}
        elif len(p) >= 12:
            rows[d] = {"kp_raw": p[3:]}
    return rows


# ---------------------------------------------------------------------------
# OMNI2 hourly
# ---------------------------------------------------------------------------

# Index map into whitespace-split OMNI2 yearly records (0-based).
# See https://omniweb.gsfc.nasa.gov/html/ow_data.html
OMNI = {
    "year": 0,
    "doy": 1,
    "hour": 2,
    "bt_avg": 8,
    "bx_gse": 12,
    "by_gse": 13,
    "bz_gse": 14,
    "by_gsm": 15,
    "bz_gsm": 16,
    "density": 23,
    "speed": 24,
    "kp10": 38,
    "dst": 40,
    "proton_gt1": 46,
    "proton_gt2": 47,
    "proton_gt4": 48,
    "proton_gt10": 49,
    "proton_gt30": 50,
    "proton_gt60": 51,
}


def parse_omni_year(text: str, day: date) -> list[dict]:
    if not text:
        return []
    doy = day.timetuple().tm_yday
    rows = []
    for line in text.splitlines():
        p = line.split()
        if len(p) < 42:
            continue
        try:
            if int(p[0]) != day.year or int(p[1]) != doy:
                continue
            hour = int(p[2])
        except ValueError:
            continue
        rec = {
            "time": datetime(day.year, day.month, day.day, hour, tzinfo=timezone.utc).isoformat(),
            "bt": _omni_num(p, 8),
            "bx_gse": _omni_num(p, 12),
            "by_gse": _omni_num(p, 13),
            "bz_gsm": _omni_num(p, 16) if len(p) > 16 else None,
            "density": _omni_num(p, 23) if len(p) > 23 else None,
            "speed": _omni_num(p, 24) if len(p) > 24 else None,
            "kp": (_omni_num(p, 38) / 10.0) if len(p) > 38 and _omni_num(p, 38) is not None else None,
            "dst": _omni_num(p, 40) if len(p) > 40 else None,
        }
        rows.append(rec)
    return rows


def _omni_num(parts, idx):
    if idx >= len(parts):
        return None
    return _num(parts[idx])


def summarize_omni(hours: list[dict]) -> dict:
    def col(name):
        vals = [h[name] for h in hours if isinstance(h.get(name), (int, float))]
        return vals

    spd = col("speed")
    den = col("density")
    bt = col("bt")
    bz = col("bz_gsm")
    dst = col("dst")
    kp = col("kp")
    last = hours[-1] if hours else {}
    phi, sector = phi_sector(last.get("bx_gse"), last.get("by_gse"))
    return {
        "n_hours": len(hours),
        "speed": _minmax(spd),
        "density": {
            "latest": last.get("density"),
            "avg": _mean(den),
        },
        "imf": {
            "bt": last.get("bt"),
            "bt_avg": _mean(bt),
            "bz_min": min(bz) if bz else None,
            "bz_max": max(bz) if bz else None,
            "bz_latest": last.get("bz_gsm"),
            "phi_deg": phi,
            "sector": sector,
        },
        "kp_obs": {
            "max": max(kp) if kp else None,
            "latest": last.get("kp"),
            "values": kp,
        },
        "dst_obs": {
            "min": min(dst) if dst else None,
            "latest": last.get("dst"),
        },
    }


def _hro_num(parts, idx):
    """OMNI HRO fill is 99.99 / 999.99 / 9999.99 depending on column."""
    val = _omni_num(parts, idx)
    if not isinstance(val, (int, float)):
        return None
    if val >= 99.9 and abs(val - round(val, 0) if False else val) >= 0:
        # reject classic fill patterns
        s = f"{val:.2f}"
        if s.replace("9", "").replace(".", "") == "" or val in (99.99, 999.99, 9999.99, 99999.99):
            return None
        if val >= 9999.98:
            return None
    if val <= -999:
        return None
    return float(val)


def parse_omni_min_file(text: str, lo: datetime, hi: datetime) -> list[dict]:
    """Parse HRO 1-min ASCII for a UTC window. Columns: Year DOY Hour Min ... Bt Bx ByGSE BzGSE ByGSM BzGSM ... V ... Np."""
    if not text:
        return []
    rows = []
    y0, y1 = lo.year, hi.year
    d0, d1 = lo.timetuple().tm_yday, hi.timetuple().tm_yday
    for line in text.splitlines():
        p = line.split()
        if len(p) < 26:
            continue
        try:
            year = int(p[0])
            doy = int(p[1])
            hour = int(p[2])
            minute = int(p[3])
        except ValueError:
            continue
        if year < y0 or year > y1:
            continue
        # cheap reject far DOY when same year
        if y0 == y1 and (doy < d0 - 1 or doy > d1 + 1):
            continue
        try:
            t = datetime(year, 1, 1, hour, minute, tzinfo=timezone.utc) + timedelta(days=doy - 1)
        except ValueError:
            continue
        if t < lo or t > hi:
            continue
        rows.append(
            {
                "time": t.isoformat(),
                "bt": _hro_num(p, 13),
                "bx_gse": _hro_num(p, 14),
                "by_gse": _hro_num(p, 15),
                "bz_gsm": _hro_num(p, 18),
                "speed": _hro_num(p, 21),
                "density": _hro_num(p, 25),
            }
        )
    return rows


def parse_goes_part_5m(text: str, window: tuple[datetime, datetime] | None = None) -> list[dict]:
    """SWPC YYYYMMDD_Gp_part_5m.txt (5-minute integral fluxes)."""
    if not text:
        return []
    lo, hi = window if window else (None, None)
    rows = []
    for line in text.splitlines():
        if not line or line[0] in "#:" or line.startswith("UTC") or line.startswith(" YR"):
            continue
        p = line.split()
        if len(p) < 14:
            continue
        try:
            year, month, day = int(p[0]), int(p[1]), int(p[2])
            hhmm = p[3].zfill(4)
            t = datetime(year, month, day, int(hhmm[:2]), int(hhmm[2:]), tzinfo=timezone.utc)
        except ValueError:
            continue
        if lo and t < lo:
            continue
        if hi and t > hi:
            continue
        rec = {
            "time": t.isoformat(),
            "proton_gt10": _num(p[8]) if len(p) > 8 else None,
            "proton_gt100": _num(p[11]) if len(p) > 11 else None,
            "electron_gt2": _num(p[13]) if len(p) > 13 else None,
        }
        rows.append(rec)
    return rows


def summarize_particle_rows(rows: list[dict], field: str) -> dict:
    series = []
    for r in rows:
        v = r.get(field)
        if isinstance(v, (int, float)) and v >= 0:
            series.append((r.get("time"), float(v)))
    if not series:
        return {"latest": None, "peak": None, "background": None, "n": 0}
    fluxes = [v for _, v in series]
    ordered = sorted(fluxes)
    bg = ordered[len(ordered) // 4]
    return {
        "latest": series[-1][1],
        "latest_time": series[-1][0],
        "peak": max(fluxes),
        "background": bg,
        "n": len(series),
        "unit": "pfu",
    }


def phi_sector(bx, by) -> tuple[float | None, str | None]:
    if not isinstance(bx, (int, float)) or not isinstance(by, (int, float)):
        return None, None
    phi = (math.degrees(math.atan2(by, bx)) + 360.0) % 360.0
    # GSE: toward (sunward / negative polarity) when Bx > 0
    sector = "toward" if bx > 0 else "away"
    return round(phi, 1), sector


def _mean(vals):
    return round(sum(vals) / len(vals), 3) if vals else None


def _minmax(vals):
    if not vals:
        return {"min": None, "avg": None, "max": None}
    return {"min": min(vals), "avg": round(sum(vals) / len(vals), 2), "max": max(vals)}


# ---------------------------------------------------------------------------
# GFZ Kp daily file
# ---------------------------------------------------------------------------

def parse_gfz_kp_day(text: str, day: date) -> dict | None:
    if not text:
        return None
    key = f"{day.year:4d} {day.month:2d} {day.day:2d}"
    # file has many header lines starting with #
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        if not line.startswith(f"{day.year}") and not re.match(
            rf"{day.year}\s+{day.month}\s+{day.day}\b", line
        ):
            continue
        p = line.split()
        # YYYY MM DD daysum Bsr dB ... Kp1..Kp8 ap1..ap8 Ap SN F10.7
        # Format described at gfz; values after date usually include 8 Kp as 0.000-9.000
        try:
            y, m, d = int(p[0]), int(p[1]), int(p[2])
        except (ValueError, IndexError):
            continue
        if date(y, m, d) != day:
            continue
        # Heuristic: eight floats in 0..9 followed by eight ap ints
        floats = []
        for tok in p[3:]:
            try:
                floats.append(float(tok))
            except ValueError:
                break
        kps = [v for v in floats if 0.0 <= v <= 9.333]
        # first 8 in 0-9 range after some bartels ints — take last 8 before aps
        # More reliable: columns documented as
        # YYYY MM DD days Bsr dB Kp1 Kp2 ... Kp8 ap1..ap8 Ap SN F107 F107adj D
        # YYYY MM DD days days_m Bsr dB Kp1..Kp8 ap1..ap8 Ap SN F10.7obs F10.7adj D
        if len(p) >= 15:
            try:
                kps = [float(x) for x in p[7:15]]
                if all(0.0 <= k <= 9.333 for k in kps):
                    return {
                        "date": day.isoformat(),
                        "kp": kps,
                        "ap": [_num(x) for x in p[15:23]] if len(p) >= 23 else None,
                        "Ap": _num(p[23]) if len(p) > 23 else None,
                        "source": "gfz",
                    }
            except ValueError:
                pass
        if len(kps) >= 8:
            return {"date": day.isoformat(), "kp": kps[:8], "source": "gfz"}
    return None


# ---------------------------------------------------------------------------
# Kyoto Dst WDC-like monthly
# ---------------------------------------------------------------------------

def parse_dst_wdc(text: str, day: date) -> list[int | None] | None:
    """Return 24 hourly Dst values for the UT day, or None."""
    if not text:
        return None
    # Kyoto .for.request: DSTYYMM*DD  X220   0  h00 h01 ... h23  daily_mean
    hours: list[int] = []
    for line in text.splitlines():
        m = re.match(rf"DST\d{{4}}\*{day.day:02d}\b(.*)$", line.strip())
        if not m:
            continue
        nums = [int(x) for x in re.findall(r"-?\d+", m.group(1))]
        # drop version-ish tokens (220, 0) until we have 24 hourly values
        # typical prefix is [220, 0] then 24 hours then daily mean
        if len(nums) >= 26:
            hours = nums[2:26]
        elif len(nums) >= 24:
            hours = nums[:24]
        if len(hours) >= 24:
            return hours[:24]
    # HTML table fallback from Kyoto presentmonth page
    if "<" in text and "DAY" in text:
        hours = []
        for line in text.splitlines():
            m = re.match(rf"\s*{day.day:2d}\s+(.+)", line)
            if m:
                nums = [int(x) for x in re.findall(r"-?\d+", m.group(1))]
                if len(nums) >= 24:
                    return nums[:24]
    return hours[:24] if len(hours) >= 24 else None


# ---------------------------------------------------------------------------
# 3-day forecast
# ---------------------------------------------------------------------------

def parse_three_day_forecast(text: str) -> dict:
    """Pull observed / forecast Kp rows from SWPC 3-day forecast (2022+)."""
    out = {"raw_issued": None, "kp_forecast": [], "r_scale": None, "s_scale": None, "g_scale": None}
    if not text:
        return out
    m = re.search(r":Issued:\s+(.+)", text)
    if m:
        out["raw_issued"] = m.group(1).strip()
    # NOAA scale line often present
    for key, pat in (
        ("r_scale", r"R[0-5]"),
        ("s_scale", r"S[0-5]"),
        ("g_scale", r"G[0-5]"),
    ):
        mm = re.search(pat, text)
        if mm:
            out[key] = mm.group(0)
    # Kp table: dates across the top, then values
    # Keep the whole geomagnetic section as structured rows if possible
    block = re.search(
        r"NOAA Kp index forecast.*?(?:\n\n|\Z)", text, re.S | re.I
    ) or re.search(r"Geomagnetic Activity Forecast.*?(?:\n\n|\Z)", text, re.S | re.I)
    if block:
        lines = [ln.rstrip() for ln in block.group(0).splitlines() if ln.strip()]
        out["kp_forecast_text"] = lines[:12]
    return out


# ---------------------------------------------------------------------------
# GOES live JSON (last ~1–7 days only)
# ---------------------------------------------------------------------------

def summarize_goes_integral(data, energy_key_substr: str, window: tuple[datetime, datetime]) -> dict:
    """Works for both electrons and protons SWPC JSON arrays."""
    lo, hi = window
    series = []
    if not data:
        return {"latest": None, "peak": None, "background": None, "n": 0}
    # electrons: list of {time_tag, flux, energy}
    # protons: list of {time_tag, flux, energy}
    for row in data:
        if isinstance(row, list):
            continue
        energy = str(row.get("energy") or row.get("energy_label") or "")
        if energy_key_substr.lower() not in energy.lower() and energy_key_substr not in energy:
            # proton files use ">=10 MeV" etc.
            if not _energy_match(energy, energy_key_substr):
                continue
        t = parse_dt(row.get("time_tag") or row.get("time"))
        flux = _num(row.get("flux"))
        if t is None or flux is None:
            continue
        if lo <= t <= hi:
            series.append((t, float(flux)))
    if not series:
        return {"latest": None, "peak": None, "background": None, "n": 0}
    series.sort()
    fluxes = [v for _, v in series]
    # background: median of the lowest half
    ordered = sorted(fluxes)
    bg = ordered[len(ordered) // 4] if ordered else None
    return {
        "latest": series[-1][1],
        "latest_time": series[-1][0].isoformat(),
        "peak": max(fluxes),
        "background": bg,
        "n": len(series),
        "unit": "pfu",
    }


def _energy_match(label: str, want: str) -> bool:
    lab = label.lower().replace(" ", "")
    w = want.lower().replace(" ", "")
    return w in lab


def summarize_rtsw(mag_rows, wind_rows, window: tuple[datetime, datetime]) -> dict:
    lo, hi = window

    def series(rows, tkey, fields):
        out = []
        if not rows:
            return out
        # SWPC products sometimes start with a header list
        start = 1 if rows and isinstance(rows[0], list) else 0
        for row in rows[start:]:
            if isinstance(row, list):
                # [time, density/bt, speed/bz, ...]
                t = parse_dt(row[0])
                rec = {"time": t}
                continue  # handled below per-product
            t = parse_dt(row.get("time_tag") or row.get("time"))
            if t is None or not (lo <= t <= hi):
                continue
            rec = {"time": t}
            for f in fields:
                rec[f] = _num(row.get(f))
            out.append(rec)
        return out

    mag = series(mag_rows, "time_tag", ["bt", "bz_gsm", "bx_gsm", "by_gsm", "bx_gse", "by_gse"])
    # fallback key names
    if not mag and mag_rows:
        mag = []
        start = 1 if mag_rows and isinstance(mag_rows[0], list) else 0
        for row in mag_rows[start:]:
            if isinstance(row, dict):
                t = parse_dt(row.get("time_tag"))
                if t is None or not (lo <= t <= hi):
                    continue
                mag.append(
                    {
                        "time": t,
                        "bt": _num(row.get("bt") or row.get("B_T")),
                        "bz_gsm": _num(row.get("bz_gsm") or row.get("Bz")),
                        "bx_gse": _num(row.get("bx_gse") or row.get("bx_gsm")),
                        "by_gse": _num(row.get("by_gse") or row.get("by_gsm")),
                    }
                )
            elif isinstance(row, list) and len(row) >= 4:
                t = parse_dt(row[0])
                if t is None or not (lo <= t <= hi):
                    continue
                mag.append({"time": t, "bt": _num(row[1]), "bz_gsm": _num(row[3])})

    wind = []
    start = 1 if wind_rows and isinstance(wind_rows[0], list) else 0
    for row in (wind_rows or [])[start:]:
        if isinstance(row, dict):
            t = parse_dt(row.get("time_tag") or row.get("time"))
            if t is None or not (lo <= t <= hi):
                continue
            wind.append(
                {
                    "time": t,
                    "speed": _num(row.get("proton_speed") or row.get("speed")),
                    "density": _num(row.get("proton_density") or row.get("density")),
                }
            )
        elif isinstance(row, list) and len(row) >= 3:
            t = parse_dt(row[0])
            if t is None or not (lo <= t <= hi):
                continue
            wind.append({"time": t, "density": _num(row[1]), "speed": _num(row[2])})

    spd = [w["speed"] for w in wind if isinstance(w.get("speed"), (int, float))]
    den = [w["density"] for w in wind if isinstance(w.get("density"), (int, float))]
    bt = [m["bt"] for m in mag if isinstance(m.get("bt"), (int, float))]
    bz = [m["bz_gsm"] for m in mag if isinstance(m.get("bz_gsm"), (int, float))]
    last_m = mag[-1] if mag else {}
    last_w = wind[-1] if wind else {}
    phi, sector = phi_sector(last_m.get("bx_gse"), last_m.get("by_gse"))
    return {
        "n_mag": len(mag),
        "n_wind": len(wind),
        "speed": _minmax(spd),
        "density": {"latest": last_w.get("density"), "avg": _mean(den)},
        "imf": {
            "bt": last_m.get("bt"),
            "bt_avg": _mean(bt),
            "bz_min": min(bz) if bz else None,
            "bz_max": max(bz) if bz else None,
            "bz_latest": last_m.get("bz_gsm"),
            "phi_deg": phi,
            "sector": sector,
        },
        "source": "swpc_rtsw",
    }


def parse_kp_json(data) -> list[dict]:
    rows = []
    if not data:
        return rows
    start = 1 if data and isinstance(data[0], list) and data[0] and data[0][0] == "time_tag" else 0
    for row in data[start:]:
        if isinstance(row, dict):
            rows.append(
                {
                    "time": row.get("time_tag"),
                    "kp": _num(row.get("Kp") or row.get("kp_index") or row.get("kp") or row.get("estimated_kp")),
                }
            )
        elif isinstance(row, list) and len(row) >= 2:
            rows.append({"time": row[0], "kp": _num(row[1])})
    return rows


def parse_dst_json(data) -> list[dict]:
    rows = []
    if not data:
        return rows
    start = 1 if data and isinstance(data[0], list) and data[0] and "time" in str(data[0][0]) else 0
    for row in data[start:]:
        if isinstance(row, dict):
            rows.append({"time": row.get("time_tag"), "dst": _num(row.get("dst"))})
        elif isinstance(row, list) and len(row) >= 2:
            rows.append({"time": row[0], "dst": _num(row[1])})
    return rows


# ---------------------------------------------------------------------------
# Forecast Discussion (2024-03+) and RSGA (2017–present)
# ---------------------------------------------------------------------------

_ISSUED_RE = re.compile(r":Issued:\s+(.+)", re.I)
_PRODUCT_RE = re.compile(r":Product:\s+(.+)", re.I)


def parse_issued(text: str) -> str | None:
    if not text:
        return None
    m = _ISSUED_RE.search(text)
    return m.group(1).strip() if m else None


def parse_issued_dt(text: str) -> datetime | None:
    raw = parse_issued(text)
    if not raw:
        return None
    raw = raw.replace(" UTC", "").replace(" UT", "").strip()
    for fmt in ("%Y %b %d %H%M", "%Y %B %d %H%M", "%d %b %Y %H%M"):
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    # "2017 Sep 06 2200 UTC" already handled; try extra spaces
    m = re.match(r"(\d{4})\s+(\w+)\s+(\d{1,2})\s+(\d{4})", raw)
    if m:
        try:
            return datetime.strptime(
                f"{m.group(1)} {m.group(2)} {int(m.group(3)):02d} {m.group(4)}",
                "%Y %b %d %H%M",
            ).replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


def _strip_preamble(text: str) -> str:
    lines = text.splitlines()
    i = 0
    while i < len(lines) and (
        not lines[i].strip()
        or lines[i].startswith("#")
        or lines[i].startswith(":")
    ):
        i += 1
    return "\n".join(lines[i:]).strip()


def parse_discussion_text(text: str) -> dict:
    """Split SWPC Forecast Discussion into topic / summary / forecast blocks."""
    out = {
        "product": "forecast_discussion",
        "issued": parse_issued(text),
        "issued_dt": None,
        "sections": {},
        "text": text or "",
    }
    if not text:
        return out
    out["issued_dt"] = (
        parse_issued_dt(text).isoformat() if parse_issued_dt(text) else None
    )
    body = _strip_preamble(text)
    # Topics: Solar Activity / Energetic Particle / Solar Wind / Geospace
    topic_re = re.compile(
        r"^(Solar Activity|Energetic Particle|Solar Wind|Geospace)\s*$",
        re.M | re.I,
    )
    parts = topic_re.split(body)
    # split keeps separators
    if len(parts) == 1:
        out["sections"]["body"] = {"text": body}
        return out
    lead = parts[0].strip()
    if lead:
        out["sections"]["_preamble"] = {"text": lead}
    for i in range(1, len(parts), 2):
        topic = parts[i].strip()
        chunk = parts[i + 1].strip() if i + 1 < len(parts) else ""
        out["sections"][topic] = _discussion_subsections(chunk)
    return out


def _discussion_subsections(chunk: str) -> dict:
    sub = {"text": chunk}
    # .24 hr Summary... / .Forecast...
    markers = list(re.finditer(r"^\.([^\n]+?)\.\.\.\s*$", chunk, re.M))
    if not markers:
        return sub
    for idx, m in enumerate(markers):
        label = m.group(1).strip()
        start = m.end()
        end = markers[idx + 1].start() if idx + 1 < len(markers) else len(chunk)
        sub[label] = chunk[start:end].strip()
    return sub


def parse_rsga_text(text: str) -> dict:
    """Parse Joint USAF/NOAA RSGA (daily ~2200 UTC)."""
    out = {
        "product": "rsga",
        "issued": parse_issued(text),
        "issued_dt": None,
        "sections": {},
        "probabilities": {},
        "text": text or "",
    }
    if not text:
        return out
    out["issued_dt"] = (
        parse_issued_dt(text).isoformat() if parse_issued_dt(text) else None
    )
    body = _strip_preamble(text)
    # Drop the title lines
    body = re.sub(
        r"^Joint USAF/NOAA.*\n(?:SDF Number.*\n)?",
        "",
        body,
        count=1,
        flags=re.M,
    )
    header_re = re.compile(
        r"^(IA\.|IB\.|IIA\.|IIB\.|III\.|IV\.|V\.|VI\.)\s+",
        re.M,
    )
    parts = header_re.split(body)
    labels = {
        "IA.": "solar_analysis",
        "IB.": "solar_forecast",
        "IIA.": "geophysical_summary",
        "IIB.": "geophysical_forecast",
        "III.": "event_probabilities",
        "IV.": "f107",
        "V.": "a_indices",
        "VI.": "geomagnetic_probabilities",
    }
    if len(parts) == 1:
        out["sections"]["body"] = parts[0].strip()
        return out
    if parts[0].strip():
        out["sections"]["_preamble"] = parts[0].strip()
    for i in range(1, len(parts), 2):
        key = parts[i].strip()
        chunk = parts[i + 1].strip() if i + 1 < len(parts) else ""
        name = labels.get(key, key)
        out["sections"][name] = re.sub(r"\s+", " ", chunk).strip() if name != "geomagnetic_probabilities" else chunk.strip()
        if name == "event_probabilities":
            out["probabilities"] = _parse_rsga_probs(chunk)
        if name == "a_indices":
            out["a_indices"] = chunk.strip()
        if name == "f107":
            out["f107"] = chunk.strip()
    return out


def _parse_rsga_probs(chunk: str) -> dict:
    probs = {}
    for line in chunk.splitlines():
        m = re.match(r"(Class M|Class X|Proton|PCAF)\s+(.+)", line.strip(), re.I)
        if m:
            probs[m.group(1)] = m.group(2).strip()
    return probs

