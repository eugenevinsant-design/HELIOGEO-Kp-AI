"""Загрузчик"""

from __future__ import annotations

import json
import re
import time
from datetime import date, datetime, timedelta, timezone
from typing import Iterable

from . import config
from .net import download_to, fetch_bytes, fetch_text
from .store import Store, as_date


def daterange(start: date, end: date) -> Iterable[date]:
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def months_in(start: date, end: date) -> Iterable[tuple[int, int]]:
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield y, m
        m += 1
        if m == 13:
            m = 1
            y += 1


def ncei_daily_url(product: str, d: date) -> str:
    folder, tmpl = config.NCEI_DAILY[product]
    return f"{config.NCEI}/{folder}/{d:%Y}/{d:%m}/{tmpl.format(ymd=d.strftime('%Y%m%d'))}"


def ncei_forecast_url(d: date, hhmm: str) -> str:
    return (
        f"{config.NCEI}/daily_reports/3day_forecast/{d:%Y}/{d:%m}/"
        f"{d:%Y%m%d}{hhmm}three_day_forecast.txt"
    )


def ncei_discussion_url(d: date, hhmm: str) -> str:
    return (
        f"{config.NCEI}/daily_reports/discussion/{d:%Y}/{d:%m}/"
        f"{d:%Y%m%d}{hhmm}forecast_discussion.txt"
    )


def ncei_rsga_url(d: date) -> str:
    return (
        f"{config.NCEI}/daily_reports/reports_solar_geophysical_activity/"
        f"{d:%Y}/{d:%m}/{d:%Y%m%d}RSGA.txt"
    )


def ncei_annual_urls(kind: str, year: int) -> list[tuple[str, int | None]]:
    folder = config.NCEI_ANNUAL[kind]
    tag = kind.upper()
    urls = [(f"{config.NCEI}/{folder}/{year}_{tag}.txt", None)]
    for q in (1, 2, 3, 4):
        urls.append((f"{config.NCEI}/{folder}/{year}Q{q}_{tag}.txt", q))
    return urls


def dst_urls(year: int, month: int) -> list[tuple[str, str]]:
    yy = year % 100
    stem = f"dst{yy:02d}{month:02d}"
    return [
        (f"{config.KYOTO}/dst_realtime/{year:04d}{month:02d}/{stem}.for.request", "realtime"),
        (f"{config.KYOTO}/dst_provisional/{year:04d}{month:02d}/{stem}.for.request", "provisional"),
        (f"{config.KYOTO}/dst_final/{year:04d}{month:02d}/{stem}.for.request", "final"),
    ]


_NC_NAME = re.compile(
    r'(?:sci|ops)_(sgps|mpsh)-l2-avg5m_(g\d{2})_d(\d{8})_v[0-9-]+\.nc',
    re.I,
)


def _list_goes_nc_month(sat: str, instrument: str, year: int, month: int) -> list[str]:
    url = (
        f"{config.NCEI_GOES_R}/{sat.replace('g', 'goes')}/l2/data/"
        f"{instrument}-l2-avg5m/{year:04d}/{month:02d}/"
    )
    try:
        html = fetch_text(url, timeout=30)
    except Exception:
        return []
    names = []
    for m in re.finditer(r'href="([^"]+\.nc)"', html):
        name = m.group(1).split("/")[-1]
        if _NC_NAME.match(name):
            names.append(name)
    return names


def pull_dscovr(store, start, end, *, skip_existing=True, sleep=0.35, verbose=True, stats=None):
    stats = stats if stats is not None else {}

    def tick(status: str) -> None:
        stats[status] = stats.get(status, 0) + 1
        if verbose:
            print(f"  {status}", flush=True)

    cache: dict[tuple, str] = {}
    for d in daterange(start, end):
        key = (d.year, d.month)
        if key not in cache:
            url = f"{config.UMBRA_DSCOVR}/{d:%Y}/{d:%m}/"
            try:
                cache[key] = fetch_text(url, timeout=30)
            except Exception:
                cache[key] = ""
            time.sleep(sleep)
        html = cache[key]
        for kind, tag in (("mag", "m1m"), ("wind", "f1m")):
            names = re.findall(rf'href="(oe_{tag}_dscovr_s{d:%Y%m%d}[^"]+\.nc)"', html)
            if not names:
                if verbose:
                    print(f"dscovr {kind} {d.isoformat()}")
                tick("missing")
                continue
            names.sort()
            fname = names[-1]
            dest = store.dscovr(d, kind, fname)
            url = f"{config.UMBRA_DSCOVR}/{d:%Y}/{d:%m}/{fname}"
            if verbose:
                print(f"dscovr {kind} {d.isoformat()} {fname}")
            tick(download_to(url, dest, skip_existing=skip_existing, timeout=90, min_bytes=1000))
            time.sleep(sleep)
    return stats


def _snapshot_solar1(store: Store, verbose: bool = True, stats: dict | None = None) -> None:
    stats = stats if stats is not None else {}
    for kind, live_name in (("mag", "rtsw_mag_1m.json"), ("wind", "rtsw_wind_1m.json")):
        try:
            rows = json.loads(store.live(live_name).read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(rows, list):
            continue
        by_day: dict[str, list] = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            src = str(row.get("source") or "").upper().replace("-", "").replace("_", "")
            if src not in {"SOLAR1", "SOLARL1", "SWFOL1"}:
                continue
            tag = str(row.get("time_tag") or "")[:10]
            if len(tag) == 10:
                by_day.setdefault(tag, []).append(row)
        for day_s, recs in by_day.items():
            dest = store.solar1_json(date.fromisoformat(day_s), kind)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(recs), encoding="utf-8")
            stats["saved"] = stats.get("saved", 0) + 1
            if verbose:
                print(f"solar1 {kind} {day_s} n={len(recs)}")


def pull_goes_nc(store, start, end, *, skip_existing=True, sleep=0.35, verbose=True, stats=None):
    """Daily NCEI GOES-R SEISS 5-min NetCDF (MPS-HI electrons, SGPS protons)."""
    stats = stats if stats is not None else {}
    cache: dict[tuple, list[str]] = {}

    def tick(status: str) -> None:
        stats[status] = stats.get(status, 0) + 1
        if verbose:
            print(f"  {status}", flush=True)

    for d in daterange(start, end):
        for instrument in ("mpsh", "sgps"):
            existing = store.goes_nc_glob(instrument, d)
            if skip_existing and existing:
                tick("skipped")
                continue
            picked = None
            sat_used = None
            for sat in config.GOES_R_SATS:
                key = (sat, instrument, d.year, d.month)
                if key not in cache:
                    cache[key] = _list_goes_nc_month(sat, instrument, d.year, d.month)
                    time.sleep(sleep)
                day_files = [n for n in cache[key] if f"_d{d:%Y%m%d}_" in n]
                if not day_files:
                    continue
                day_files.sort()
                picked = day_files[-1]
                sat_used = sat
                break
            if not picked:
                if verbose:
                    print(f"goes_nc {instrument} {d.isoformat()}")
                tick("missing")
                continue
            url = (
                f"{config.NCEI_GOES_R}/{sat_used.replace('g', 'goes')}/l2/data/"
                f"{instrument}-l2-avg5m/{d:%Y}/{d:%m}/{picked}"
            )
            dest = store.goes_nc(instrument, sat_used, d, picked)
            if verbose:
                print(f"goes_nc {instrument} {sat_used} {d.isoformat()} {picked}")
            tick(download_to(url, dest, skip_existing=skip_existing, timeout=120, min_bytes=1000))
            time.sleep(sleep)
    return stats


def pull_range(
    store: Store,
    start,
    end,
    *,
    products: list[str] | None = None,
    skip_existing: bool = True,
    sleep: float = 0.35,
    verbose: bool = True,
) -> dict:
    start = as_date(start)
    end = as_date(end)
    if end < start:
        start, end = end, start
    wanted = set(
        products
        or [
            "daily",
            "forecast",
            "discussion",
            "rsga",
            "annual",
            "omni",
            "omni_min",
            "goes_part",
            "goes_nc",
            "ace",
            "dscovr",
            "solar1",
            "donki",
            "kp",
            "dst",
            "live",
        ]
    )
    stats: dict[str, int] = {}

    def tick(status: str) -> None:
        stats[status] = stats.get(status, 0) + 1
        if verbose:
            print(f"  {status}", flush=True)

    if "daily" in wanted:
        for product in config.NCEI_DAILY:
            for d in daterange(start, end):
                url = ncei_daily_url(product, d)
                dest = store.daily(product, d)
                if verbose:
                    print(f"{product} {d.isoformat()} {url}")
                tick(download_to(url, dest, skip_existing=skip_existing))
                time.sleep(sleep)

    if "forecast" in wanted:
        # product only exists 2022-03 onward
        f0 = max(start, date(2022, 3, 1))
        if end >= f0:
            for d in daterange(f0, end):
                for hhmm in ("0030", "1230"):
                    url = ncei_forecast_url(d, hhmm)
                    dest = store.forecast(d, hhmm)
                    if verbose:
                        print(f"forecast {d} {hhmm}")
                    tick(download_to(url, dest, skip_existing=skip_existing))
                    time.sleep(sleep)

    if "discussion" in wanted:
        d0 = date(*config.DISCUSSION_START)
        f0 = max(start, d0)
        if end >= f0:
            for d in daterange(f0, end):
                for hhmm in ("0030", "1230"):
                    url = ncei_discussion_url(d, hhmm)
                    dest = store.discussion(d, hhmm)
                    if verbose:
                        print(f"discussion {d} {hhmm}")
                    tick(download_to(url, dest, skip_existing=skip_existing))
                    time.sleep(sleep)

    if "rsga" in wanted:
        for d in daterange(start, end):
            url = ncei_rsga_url(d)
            dest = store.rsga(d)
            if verbose:
                print(f"rsga {d.isoformat()}")
            tick(download_to(url, dest, skip_existing=skip_existing))
            time.sleep(sleep)

    if "annual" in wanted:
        for kind in config.NCEI_ANNUAL:
            for year in range(start.year, end.year + 1):
                for url, q in ncei_annual_urls(kind, year):
                    dest = store.annual(kind, year, q)
                    if verbose:
                        print(f"annual {kind} {year} Q{q or '-'} ")
                    tick(download_to(url, dest, skip_existing=skip_existing))
                    time.sleep(sleep)

    if "omni" in wanted:
        for year in range(start.year, end.year + 1):
            url = f"{config.SPDF}/omni2_{year}.dat"
            dest = store.omni(year)
            # current year is refreshed even if present
            skip = skip_existing and year < date.today().year
            if verbose:
                print(f"omni {year} {url}")
            tick(download_to(url, dest, skip_existing=skip, timeout=180, min_bytes=200))
            time.sleep(sleep)

    if "omni_min" in wanted:
        for y, m in months_in(start, end):
            url = f"{config.SPDF_HRO}/monthly_1min/omni_min{y:04d}{m:02d}.asc"
            dest = store.omni_min(y, m)
            today = date.today()
            skip = skip_existing and (y, m) < (today.year, today.month)
            if verbose:
                print(f"omni_min {y}-{m:02d}")
            tick(download_to(url, dest, skip_existing=skip, timeout=180, min_bytes=200))
            time.sleep(sleep)

    if "goes_part" in wanted:
        last = date(*config.GOES_PART_MIRROR_END)
        for d in daterange(start, end):
            if d > last:
                continue
            for which in ("Gp", "Gs"):
                url = f"{config.UMBRA_PART}/{d:%Y%m%d}_{which}_part_5m.txt"
                dest = store.goes_part(d, which)
                if verbose:
                    print(f"goes_part {which} {d.isoformat()}")
                tick(download_to(url, dest, skip_existing=skip_existing, timeout=60, min_bytes=200))
                time.sleep(sleep)

    if "goes_nc" in wanted:
        pull_goes_nc(store, start, end, skip_existing=skip_existing, sleep=sleep, verbose=verbose, stats=stats)

    if "ace" in wanted:
        for d in daterange(start, end):
            for kind, fname in (("mag", "ace_mag_1m.txt"), ("swepam", "ace_swepam_1m.txt")):
                url = f"{config.UMBRA_ACE}/{d:%Y%m%d}_{fname}"
                dest = store.ace(d, "mag" if kind == "mag" else "swepam")
                if verbose:
                    print(f"ace {kind} {d.isoformat()}")
                tick(download_to(url, dest, skip_existing=skip_existing, timeout=60, min_bytes=200))
                time.sleep(sleep)

    if "dscovr" in wanted:
        pull_dscovr(store, start, end, skip_existing=skip_existing, sleep=sleep, verbose=verbose, stats=stats)

    if "solar1" in wanted:
        # archive grows from live RTSW snapshots (no public daily NetCDF yet)
        if verbose:
            print("solar1: snapshots come from live RTSW (source=SOLAR1)")

    if "donki" in wanted:
        for y, m in months_in(start, end):
            first = date(y, m, 1)
            if m == 12:
                last = date(y, 12, 31)
            else:
                last = date(y, m + 1, 1) - timedelta(days=1)
            last = min(last, end)
            first = max(first, start)
            for kind, path in (
                ("CME", store.donki("cme", y, m)),
                ("CMEAnalysis", store.donki("cmeanalysis", y, m)),
            ):
                extra = "&mostAccurateOnly=true" if kind == "CMEAnalysis" else ""
                url = (
                    f"{config.DONKI}/{kind}"
                    f"?startDate={first.isoformat()}&endDate={last.isoformat()}{extra}"
                )
                if verbose:
                    print(f"donki {kind} {y}-{m:02d}")
                # always refresh current month
                skip = skip_existing and (y, m) < (date.today().year, date.today().month)
                tick(download_to(url, path, skip_existing=skip, timeout=120, min_bytes=2))
                time.sleep(max(sleep, 0.6))

    if "kp" in wanted:
        if verbose:
            print("gfz Kp since 1932")
        tick(download_to(config.GFZ_KP, store.gfz_kp(), skip_existing=False, timeout=120, min_bytes=1000))

    if "dst" in wanted:
        for y, m in months_in(start, end):
            for url, level in dst_urls(y, m):
                dest = store.dst(y, m, level)
                if verbose:
                    print(f"dst {level} {y}-{m:02d}")
                tick(download_to(url, dest, skip_existing=skip_existing, min_bytes=50))
                time.sleep(sleep)

    if "live" in wanted:
        pull_live(store, verbose=verbose, stats=stats)

    rec = {
        "finished": datetime.now(timezone.utc).isoformat(),
        "start": start.isoformat(),
        "end": end.isoformat(),
        "stats": stats,
    }
    with store.log_path().open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    return stats


def pull_live(store: Store, verbose: bool = True, stats: dict | None = None) -> dict:
    stats = stats if stats is not None else {}
    for name, url in config.LIVE_FILES.items():
        dest = store.live(name)
        if verbose:
            print(f"live {name}")
        status = download_to(url, dest, skip_existing=False, timeout=90, min_bytes=2)
        stats[status] = stats.get(status, 0) + 1
        if verbose:
            print(f"  {status}")
        time.sleep(0.25)
    _snapshot_goes_json(store, verbose=verbose, stats=stats)
    _snapshot_solar1(store, verbose=verbose, stats=stats)
    return stats


def _snapshot_goes_json(store: Store, verbose: bool = True, stats: dict | None = None) -> None:
    """Split live 1/7-day GOES JSON into dated warehouse files (post-2020 counters)."""
    stats = stats if stats is not None else {}
    for kind, live_names in (
        ("protons", ("goes_protons_7day.json", "goes_protons_1day.json")),
        ("electrons", ("goes_electrons_7day.json", "goes_electrons_1day.json")),
    ):
        rows = []
        for name in live_names:
            chunk = []
            try:
                text = store.live(name).read_text(encoding="utf-8")
                chunk = json.loads(text)
            except Exception:
                continue
            if isinstance(chunk, list):
                rows.extend(chunk)
        by_day: dict[str, list] = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            tag = str(row.get("time_tag") or "")[:10]
            if len(tag) == 10:
                by_day.setdefault(tag, []).append(row)
        for day_s, recs in by_day.items():
            dest = store.goes_json(date.fromisoformat(day_s), kind)
            if dest.exists() and dest.stat().st_size > 50:
                # merge unique time+energy
                try:
                    old = json.loads(dest.read_text(encoding="utf-8"))
                except Exception:
                    old = []
                seen = {
                    (r.get("time_tag"), r.get("energy"))
                    for r in old
                    if isinstance(r, dict)
                }
                extra = [r for r in recs if (r.get("time_tag"), r.get("energy")) not in seen]
                if extra:
                    dest.write_text(json.dumps(old + extra), encoding="utf-8")
                    stats["saved"] = stats.get("saved", 0) + 1
                else:
                    stats["skipped"] = stats.get("skipped", 0) + 1
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(json.dumps(recs), encoding="utf-8")
                stats["saved"] = stats.get("saved", 0) + 1
            if verbose:
                print(f"goesjson {kind} {day_s}")



def pull_update(store: Store, lookback_days: int = 4, verbose: bool = True) -> dict:
    """Cron entry: refresh recent daily files + live + current-year auxiliaries."""
    today = datetime.now(timezone.utc).date()
    start = today - timedelta(days=lookback_days)
    # recent daily products must be re-fetched (events.txt is rewritten for 3 days)
    stats = pull_range(
        store,
        start,
        today,
        products=["daily", "forecast", "discussion", "rsga", "goes_part", "goes_nc", "ace", "dscovr", "donki", "live"],
        skip_existing=False,
        verbose=verbose,
    )
    # refresh rolling yearly files
    extra = pull_range(
        store,
        date(today.year, 1, 1),
        today,
        products=["omni", "kp", "dst", "annual"],
        skip_existing=False,
        verbose=verbose,
    )
    for k, v in extra.items():
        stats[k] = stats.get(k, 0) + v
    return stats
