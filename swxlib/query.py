"""Сборка JSON"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from . import parse
from .store import Store, as_date


def _dt(value) -> datetime:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    s = str(value).strip()
    if s.lower() in {"now", "latest"}:
        return datetime.now(timezone.utc)
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    if "T" not in s:
        # date only → 12:00 UTC of that day (mid-UT-day snapshot)
        d = date.fromisoformat(s)
        return datetime(d.year, d.month, d.day, 12, 0, tzinfo=timezone.utc)
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _window(q: datetime, spec: str) -> tuple[datetime, datetime]:
    spec = (spec or "ut_day").lower()
    if spec in {"ut_day", "day", "24h", "24hr"}:
        start = datetime(q.year, q.month, q.day, tzinfo=timezone.utc)
        return start, start + timedelta(days=1) - timedelta(seconds=1)
    if spec.endswith("h") and spec[:-1].isdigit():
        hours = int(spec[:-1])
        return q - timedelta(hours=hours), q
    if spec.endswith("d") and spec[:-1].isdigit():
        days = int(spec[:-1])
        return q - timedelta(days=days), q
    start = datetime(q.year, q.month, q.day, tzinfo=timezone.utc)
    return start, start + timedelta(days=1) - timedelta(seconds=1)


def _src(path: Path | None, product: str) -> dict | None:
    if not path or not path.exists():
        return None
    return {
        "product": product,
        "path": str(path),
        "bytes": path.stat().st_size,
        "mtime": datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat(),
    }


def _recent_enough(path: Path, hours: float = 6) -> bool:
    if not path.exists():
        return False
    age = datetime.now(timezone.utc).timestamp() - path.stat().st_mtime
    return age <= hours * 3600


def query(
    when,
    *,
    data_dir=None,
    window: str = "ut_day",
    use_live: bool | None = None,
) -> dict:
    store = Store(data_dir)
    q = _dt(when)
    day = q.date()
    prev = day - timedelta(days=1)
    lo, hi = _window(q, window)
    sources = []
    notes = []

    now = datetime.now(timezone.utc)
    if use_live is None:
        use_live = (now - q) <= timedelta(days=2)

    # ---- active regions ----
    srs_path = store.daily("srs", day)
    srs_prev_path = store.daily("srs", prev)
    srs_text = parse._read(srs_path)
    if not srs_text and use_live:
        srs_text = parse._read(store.live("srs.txt"))
        srs_path = store.live("srs.txt")
    regions = parse.parse_srs_text(srs_text or "", observed=day)
    prev_regions = parse.parse_srs_text(parse._read(srs_prev_path) or "", observed=prev)
    if not regions and use_live:
        live_sr = parse._load_json(store.live("solar_regions.json")) or []
        src = _src(store.live("solar_regions.json"), "solar_regions.json")
        if src:
            sources.append(src)
        # keep rows for the query date if present, else latest date in file
        dates = sorted({r.get("observed_date") for r in live_sr if r.get("observed_date")})
        want = day.isoformat()
        if want not in dates and dates:
            want = dates[-1]
            notes.append(f"solar_regions.json has no {day}, using {want}")
        regions = []
        for r in live_sr:
            if r.get("observed_date") != want:
                continue
            regions.append(
                {
                    "noaa": r.get("region"),
                    "location": r.get("location"),
                    "carrington_lon": r.get("carrington_longitude"),
                    "area": r.get("area"),
                    "mcintosh": r.get("spot_class"),
                    "extent": r.get("extent"),
                    "spots": r.get("number_spots"),
                    "magnetic": r.get("mag_class"),
                    "observed_date": r.get("observed_date"),
                }
            )
        prev_want = (date.fromisoformat(want) - timedelta(days=1)).isoformat()
        prev_regions = []
        for r in live_sr:
            if r.get("observed_date") != prev_want:
                continue
            prev_regions.append(
                {
                    "noaa": r.get("region"),
                    "area": r.get("area"),
                    "spots": r.get("number_spots"),
                    "mcintosh": r.get("spot_class"),
                    "magnetic": r.get("mag_class"),
                    "observed_date": r.get("observed_date"),
                }
            )
    else:
        src = _src(srs_path, "srs")
        if src:
            sources.append(src)
    regions = parse.attach_growth(regions, prev_regions)

    # ---- flares / radio ----
    ev_path = store.daily("events", day)
    ev_text = parse._read(ev_path)
    events = parse.parse_events_text(ev_text or "", day) if ev_text else []
    if ev_text:
        src = _src(ev_path, "events")
        if src:
            sources.append(src)
    if not events and use_live:
        live_ev = parse._load_json(store.live("edited_events.json"))
        if live_ev:
            events = [
                e
                for e in parse.parse_edited_events_json(live_ev)
                if e.get("begin") and e["begin"][:10] == day.isoformat()
            ]
            src = _src(store.live("edited_events.json"), "edited_events.json")
            if src:
                sources.append(src)
    flares = parse.flares_from_events(events)

    # ---- CMEs (DONKI month file) ----
    cme_path = store.donki("cme", day.year, day.month)
    ana_path = store.donki("cmeanalysis", day.year, day.month)
    cmes_all = parse.parse_donki_cmes(
        parse._load_json(cme_path) or [],
        parse._load_json(ana_path) or [],
    )
    cmes = []
    for c in cmes_all:
        t = parse.parse_dt(c.get("time"))
        if t and lo.date() <= t.date() <= hi.date():
            cmes.append(c)
    for p, name in ((cme_path, "donki_cme"), (ana_path, "donki_cmeanalysis")):
        src = _src(p, name)
        if src:
            sources.append(src)

    # ---- particles ----
    particles = _particles(store, day, lo, hi, use_live, sources, notes)

    # ---- solar wind / IMF / Kp / Dst ----
    solar_wind, geomag = _heliosphere(store, q, day, lo, hi, use_live, sources, notes)

    # forecast
    fcst = _forecast(store, day, use_live, sources)
    geomag["fcst"] = fcst

    return {
        "query_time": q.isoformat(),
        "window": {"spec": window, "start": lo.isoformat(), "end": hi.isoformat()},
        "active_regions": regions,
        "flares": flares,
        "cmes": cmes,
        "particles": particles,
        "solar_wind": solar_wind,
        "geomag": geomag,
        "sources": sources,
        "notes": notes,
    }


def _particles(store, day, lo, hi, use_live, sources, notes) -> dict:
    dayind = parse.parse_dayind(parse._read(store.daily("dayind", day)) or "")
    if dayind:
        src = _src(store.daily("dayind", day), "dayind")
        if src:
            sources.append(src)
    dpd = {}
    for qtr in (None, 1, 2, 3, 4):
        p = store.annual("dpd", day.year, qtr)
        if p.exists():
            dpd.update(parse.parse_dpd_file(parse._read(p) or ""))
            src = _src(p, "dpd")
            if src:
                sources.append(src)
    daily = dict(dpd.get(day) or {})
    daily.update({k: v for k, v in dayind.items() if k.startswith(("proton", "electron"))})

    e2 = {
        "daily_fluence": daily.get("electron_fluence_gt2"),
        "latest": None,
        "peak": None,
        "background": None,
        "alert": None,
        "unit_fluence": "cm-2 sr-1 day-1",
    }
    p10 = {
        "daily_fluence": daily.get("proton_fluence_gt10"),
        "latest": None,
        "peak": None,
        "background": None,
    }
    p100 = {
        "daily_fluence": daily.get("proton_fluence_gt100"),
        "latest": None,
        "peak": None,
        "background": None,
    }

    # Historical 5-min counters: SWPC Gp_part_5m (through 2020-03) then dated JSON snapshots
    part_rows = []
    for which in ("Gp", "Gs"):
        pth = store.goes_part(day, which)
        raw = parse._read(pth)
        if raw:
            part_rows = parse.parse_goes_part_5m(raw, (lo, hi))
            src = _src(pth, f"goes_part_{which}")
            if src:
                sources.append(src)
            if part_rows:
                break
    if part_rows:
        e2.update(parse.summarize_particle_rows(part_rows, "electron_gt2"))
        p10.update(parse.summarize_particle_rows(part_rows, "proton_gt10"))
        p100.update(parse.summarize_particle_rows(part_rows, "proton_gt100"))

    if not part_rows:
        ej = parse._load_json(store.goes_json(day, "electrons"))
        pj = parse._load_json(store.goes_json(day, "protons"))
        if ej:
            e2.update(parse.summarize_goes_integral(ej, "2 MeV", (lo, hi)))
            src = _src(store.goes_json(day, "electrons"), "goesjson_electrons")
            if src:
                sources.append(src)
        if pj:
            p10.update(parse.summarize_goes_integral(pj, "10 MeV", (lo, hi)))
            p100.update(parse.summarize_goes_integral(pj, "100 MeV", (lo, hi)))
            src = _src(store.goes_json(day, "protons"), "goesjson_protons")
            if src:
                sources.append(src)

    # NCEI GOES-R NetCDF (fills 2020-03+ when text files stop)
    if e2.get("peak") is None or p10.get("peak") is None:
        from . import parse_goesnc

        days = []
        cur = lo.date()
        while cur <= hi.date():
            days.append(cur)
            cur += timedelta(days=1)
        e_rows, p_rows = [], []
        for d0 in days:
            for pth in store.goes_nc_glob("mpsh", d0):
                e_rows.extend(parse_goesnc.parse_mpsh(pth, (lo, hi)))
                src = _src(pth, "goes_nc_mpsh")
                if src:
                    sources.append(src)
            for pth in store.goes_nc_glob("sgps", d0):
                p_rows.extend(parse_goesnc.parse_sgps(pth, (lo, hi)))
                src = _src(pth, "goes_nc_sgps")
                if src:
                    sources.append(src)
        if e_rows and e2.get("peak") is None:
            e2.update(parse.summarize_particle_rows(e_rows, "electron_gt2"))
            e2["source"] = "goes_nc_mpsh"
        if p_rows and p10.get("peak") is None:
            p10.update(parse.summarize_particle_rows(p_rows, "proton_gt10"))
            p10["source"] = "goes_nc_sgps_diff"
            p10["note"] = "sum of SGPS differential channels with E_low >= 10 MeV"
        if p_rows and p100.get("peak") is None:
            p100.update(parse.summarize_particle_rows(p_rows, "proton_gt100"))
            p100["source"] = "goes_nc_sgps_diff"
            p100["note"] = "sum of SGPS differential channels with E_low >= 100 MeV"
        if p_rows:
            extra = parse.summarize_particle_rows(p_rows, "proton_gt500")
            if extra.get("n"):
                p100["gt500"] = extra

    if use_live:
        ejson = parse._load_json(store.live("goes_electrons_7day.json")) or parse._load_json(
            store.live("goes_electrons_1day.json")
        )
        pjson = parse._load_json(store.live("goes_protons_7day.json")) or parse._load_json(
            store.live("goes_protons_1day.json")
        )
        if ejson:
            e2.update(parse.summarize_goes_integral(ejson, "2 MeV", (lo, hi)))
            src = _src(store.live("goes_electrons_1day.json"), "goes_electrons")
            if src:
                sources.append(src)
        if pjson:
            p10.update(parse.summarize_goes_integral(pjson, "10 MeV", (lo, hi)))
            p100.update(parse.summarize_goes_integral(pjson, "100 MeV", (lo, hi)))
            src = _src(store.live("goes_protons_1day.json"), "goes_protons")
            if src:
                sources.append(src)
        scales = parse._load_json(store.live("noaa_scales.json"))
        alerts = parse._load_json(store.live("alerts.json")) or []
        s_scale = None
        if isinstance(scales, dict):
            # several historical shapes
            for key in ("0", "S", "s_scale"):
                block = scales.get(key) if key in scales else None
                if isinstance(block, dict) and "Scale" in block:
                    s_scale = block.get("Scale")
            if s_scale is None:
                # {"S":{"Scale":"S1",...}} or list
                inner = scales.get("S") or scales.get("s")
                if isinstance(inner, dict):
                    s_scale = inner.get("Scale") or inner.get("scale")
        alert_flags = []
        for a in alerts:
            msg = json.dumps(a).upper() if not isinstance(a, str) else a.upper()
            if "ELECTRON 2 MEV" in msg or "ALTEF3" in msg:
                e2["alert"] = True
                alert_flags.append("electron_gt2")
            if "PROTON 10 MEV" in msg or "ALTTP2" in msg:
                alert_flags.append("proton_gt10")
            if "PROTON 100 MEV" in msg or "ALTTP4" in msg:
                alert_flags.append("proton_gt100")
        src = _src(store.live("noaa_scales.json"), "noaa_scales")
        if src:
            sources.append(src)
    else:
        s_scale = None
        alert_flags = []

    # historical SEP proxy from daily fluence
    from .config import FLUENCE_SEP_GT10, FLUENCE_SEP_GT100

    gt10_event = False
    gt100_event = False
    if isinstance(p10.get("peak"), (int, float)) and p10["peak"] >= 10:
        gt10_event = True
    if isinstance(p100.get("peak"), (int, float)) and p100["peak"] >= 1:
        gt100_event = True
    if isinstance(p10.get("daily_fluence"), (int, float)) and p10["daily_fluence"] >= FLUENCE_SEP_GT10:
        gt10_event = True
    if isinstance(p100.get("daily_fluence"), (int, float)) and p100["daily_fluence"] >= FLUENCE_SEP_GT100:
        gt100_event = True
    if "proton_gt10" in alert_flags:
        gt10_event = True
    if "proton_gt100" in alert_flags:
        gt100_event = True

    return {
        "electron_gt2mev": e2,
        "proton_gt10mev": p10,
        "proton_gt100mev": p100,
        "sep": {
            "s_scale": s_scale,
            "gt10_event": gt10_event,
            "gt100_event": gt100_event,
            "alert_flags": alert_flags,
            "note": "Peak/background from 5-min GOES counters when stocked (Gp_part through 2020-03, dated JSON after). Fluence from dayind/DPD.",
        },
    }


def _heliosphere(store, q, day, lo, hi, use_live, sources, notes):
    solar_wind = None
    geomag = {
        "kp_obs": None,
        "kp_est_now": None,
        "dst_obs": None,
        "dst_min_day": None,
        "g_scale_now": None,
        "current_level": None,
    }

    # L1 in situ: SOLAR-1 (if stocked) > DSCOVR > ACE. OMNI is not used for wind.
    from . import parse_l1

    days = []
    cur = lo.date()
    while cur <= hi.date():
        days.append(cur)
        cur += timedelta(days=1)

    def collect(name: str):
        mag, wind = [], []
        if name == "ACE":
            for d0 in days:
                pmag = store.ace(d0, "mag")
                psw = store.ace(d0, "swepam")
                mag.extend(parse_l1.parse_ace_mag(parse._read(pmag) or "", (lo, hi)))
                wind.extend(parse_l1.parse_ace_swepam(parse._read(psw) or "", (lo, hi)))
                for p, tag in ((pmag, "ace_mag"), (psw, "ace_swepam")):
                    s = _src(p, tag)
                    if s:
                        sources.append(s)
        elif name == "DSCOVR":
            for d0 in days:
                for pth in store.dscovr_glob(d0, "mag"):
                    mag.extend(parse_l1.parse_dscovr_nc(pth, "mag", (lo, hi)))
                    s = _src(pth, "dscovr_m1m")
                    if s:
                        sources.append(s)
                for pth in store.dscovr_glob(d0, "wind"):
                    wind.extend(parse_l1.parse_dscovr_nc(pth, "wind", (lo, hi)))
                    s = _src(pth, "dscovr_f1m")
                    if s:
                        sources.append(s)
        elif name == "SOLAR1":
            for d0 in days:
                mj = parse._load_json(store.solar1_json(d0, "mag"))
                wj = parse._load_json(store.solar1_json(d0, "wind"))
                if mj:
                    mag.extend(parse_l1.parse_rtsw_source(mj, "SOLAR1", "mag", (lo, hi)))
                    s = _src(store.solar1_json(d0, "mag"), "solar1_mag")
                    if s:
                        sources.append(s)
                if wj:
                    wind.extend(parse_l1.parse_rtsw_source(wj, "SOLAR1", "wind", (lo, hi)))
                    s = _src(store.solar1_json(d0, "wind"), "solar1_wind")
                    if s:
                        sources.append(s)
            if use_live:
                mag.extend(
                    parse_l1.parse_rtsw_source(
                        parse._load_json(store.live("rtsw_mag_1m.json")) or [],
                        "SOLAR1",
                        "mag",
                        (lo, hi),
                    )
                )
                wind.extend(
                    parse_l1.parse_rtsw_source(
                        parse._load_json(store.live("rtsw_wind_1m.json")) or [],
                        "SOLAR1",
                        "wind",
                        (lo, hi),
                    )
                )
        return parse_l1.merge_mag_wind(mag, wind)

    by_sc = {}
    for name in ("SOLAR1", "DSCOVR", "ACE"):
        rows = collect(name)
        if rows:
            by_sc[name] = parse_l1.summarize_l1(rows, name)
    if by_sc:
        solar_wind = dict(next(iter(by_sc.values())))
        solar_wind["available_spacecraft"] = list(by_sc)
        solar_wind["by_spacecraft"] = by_sc

    # OMNI2 only as Kp/Dst fallback (not for speed/IMF)
    omni_text = parse._read(store.omni(day.year))
    hours = parse.parse_omni_year(omni_text or "", day) if omni_text else []
    if hours:
        src = _src(store.omni(day.year), "omni2")
        if src:
            sources.append(src)
        geomag["kp_obs"] = {
            "max": max(h["kp"] for h in hours if isinstance(h.get("kp"), (int, float))) if any(isinstance(h.get("kp"), (int, float)) for h in hours) else None,
            "latest": hours[-1].get("kp"),
            "source": "omni2",
        }
        dst_vals = [h["dst"] for h in hours if isinstance(h.get("dst"), (int, float))]
        if dst_vals:
            geomag["dst_obs"] = hours[-1].get("dst")
            geomag["dst_min_day"] = min(dst_vals)

    # GFZ Kp overlay (definitive / nowcast hybrid)
    gfz = parse.parse_gfz_kp_day(parse._read(store.gfz_kp()) or "", day)
    if gfz:
        src = _src(store.gfz_kp(), "gfz_kp")
        if src:
            sources.append(src)
        geomag["kp_obs"] = {
            "values": gfz.get("kp"),
            "max": max(gfz["kp"]) if gfz.get("kp") else None,
            "source": "gfz",
        }

    # Kyoto Dst overlay
    dst_hours = None
    for level in ("final", "provisional", "realtime"):
        p = store.dst(day.year, day.month, level)
        dst_hours = parse.parse_dst_wdc(parse._read(p) or "", day)
        if dst_hours:
            src = _src(p, f"dst_{level}")
            if src:
                sources.append(src)
            geomag["dst_obs"] = dst_hours[min(q.hour, 23)]
            geomag["dst_min_day"] = min(v for v in dst_hours if v is not None)
            geomag["dst_source"] = level
            break

    # Live RTSW / Kp / Dst if query is recent
    if use_live:
        mag = parse._load_json(store.live("rtsw_mag_1m.json"))
        wind = parse._load_json(store.live("rtsw_wind_1m.json"))
        by_sc = dict((solar_wind or {}).get("by_spacecraft") or {})
        saw = False
        for sc in ("SOLAR1", "ACE", "DSCOVR"):
            mrows = parse_l1.parse_rtsw_source(mag or [], sc, "mag", (lo, hi))
            wrows = parse_l1.parse_rtsw_source(wind or [], sc, "wind", (lo, hi))
            merged = parse_l1.merge_mag_wind(mrows, wrows)
            if merged:
                by_sc[sc] = parse_l1.summarize_l1(merged, sc)
                saw = True
        if by_sc:
            primary = next(n for n in ("SOLAR1", "DSCOVR", "ACE") if n in by_sc)
            solar_wind = dict(by_sc[primary])
            solar_wind["available_spacecraft"] = [n for n in ("SOLAR1", "DSCOVR", "ACE") if n in by_sc]
            solar_wind["by_spacecraft"] = by_sc
        if saw:
            src = _src(store.live("rtsw_mag_1m.json"), "rtsw_mag")
            if src:
                sources.append(src)
            src = _src(store.live("rtsw_wind_1m.json"), "rtsw_wind")
            if src:
                sources.append(src)
        kp_rows = parse.parse_kp_json(parse._load_json(store.live("kp.json")))
        if kp_rows:
            last = kp_rows[-1]
            geomag["kp_est_now"] = last.get("kp")
            geomag["kp_est_time"] = last.get("time")
            src = _src(store.live("kp.json"), "kp_json")
            if src:
                sources.append(src)
        dst_rows = parse.parse_dst_json(parse._load_json(store.live("kyoto_dst.json")))
        if dst_rows:
            last = dst_rows[-1]
            geomag["dst_obs"] = last.get("dst")
            geomag["dst_time"] = last.get("time")
            geomag["dst_source"] = "swpc_kyoto_json"
            src = _src(store.live("kyoto_dst.json"), "kyoto_dst_json")
            if src:
                sources.append(src)
        scales = parse._load_json(store.live("noaa_scales.json"))
        if isinstance(scales, dict):
            current = scales.get("0") if isinstance(scales.get("0"), dict) else scales
            g = current.get("G") if isinstance(current, dict) else None
            if not isinstance(g, dict):
                g = scales.get("G") or scales.get("g")
            if isinstance(g, dict) and g.get("Scale") is not None:
                s = str(g.get("Scale"))
                geomag["g_scale_now"] = s if s.upper().startswith("G") else f"G{s}"

    # current level string
    kp_now = geomag.get("kp_est_now")
    if kp_now is None and isinstance(geomag.get("kp_obs"), dict):
        kp_now = geomag["kp_obs"].get("latest") or geomag["kp_obs"].get("max")
    dst_now = geomag.get("dst_obs")
    geomag["current_level"] = {
        "kp": kp_now,
        "dst": dst_now,
        "g_scale": geomag.get("g_scale_now"),
    }
    if solar_wind is None:
        solar_wind = {
            "speed": {"min": None, "avg": None, "max": None},
            "density": {"latest": None, "avg": None},
            "imf": {
                "bt": None,
                "bz_min": None,
                "bz_max": None,
                "phi_deg": None,
                "sector": None,
            },
            "source": None,
        }
        notes.append("No L1 solar wind (ACE/DSCOVR/SOLAR-1) for this datetime — run the downloader.")
    return solar_wind, geomag


def _forecast(store, day, use_live, sources) -> dict:
    text = None
    path = None
    for hhmm in ("1230", "0030"):
        p = store.forecast(day, hhmm)
        text = parse._read(p)
        if text:
            path = p
            break
    if not text and use_live:
        path = store.live("three_day_forecast.txt")
        text = parse._read(path)
    parsed = parse.parse_three_day_forecast(text or "")
    src = _src(path, "three_day_forecast")
    if src:
        sources.append(src)
    # also try daypre (2013+)
    pre = parse._read(store.daily("daypre", day))
    if pre:
        parsed["daypre_excerpt"] = [
            ln.rstrip() for ln in pre.splitlines() if ln.strip() and not ln.startswith("#")
        ][:25]
        src = _src(store.daily("daypre", day), "daypre")
        if src:
            sources.append(src)
    kp_fc = parse.parse_kp_json(parse._load_json(store.live("kp_forecast.json"))) if use_live else []
    if kp_fc:
        parsed["kp_forecast_json"] = kp_fc
        src = _src(store.live("kp_forecast.json"), "kp_forecast_json")
        if src:
            sources.append(src)
    return parsed
