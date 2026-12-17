"""Загружает  Forecast Discussion (или RSGA)"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from . import config, parse
from .query import _dt
from .store import Store


CYCLES = ("0030", "1230")


def _issued_for(d: date, hhmm: str) -> datetime:
    return datetime(d.year, d.month, d.day, int(hhmm[:2]), int(hhmm[2:]), tzinfo=timezone.utc)


def _rsga_issued(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, 22, 0, tzinfo=timezone.utc)


def _src(path: Path | None, product: str) -> dict | None:
    if not path or not path.exists():
        return None
    return {
        "product": product,
        "path": str(path),
        "bytes": path.stat().st_size,
        "mtime": datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat(),
    }


def _parse_any(text: str, kind: str) -> dict:
    if kind == "discussion":
        return parse.parse_discussion_text(text)
    return parse.parse_rsga_text(text)


def candidates(store: Store, q: datetime) -> list[dict]:
    """Issuances at or before q, newest first. Looks back 3 days."""
    found = []
    day0 = q.date()
    disc_start = date(*config.DISCUSSION_START)
    for back in range(0, 4):
        d = day0 - timedelta(days=back)
        if d >= disc_start:
            for hhmm in CYCLES:
                issued = _issued_for(d, hhmm)
                if issued > q:
                    continue
                path = store.discussion(d, hhmm)
                text = parse._read(path)
                if text:
                    found.append(
                        {
                            "kind": "discussion",
                            "cycle": hhmm,
                            "issued_guess": issued.isoformat(),
                            "path": path,
                            "text": text,
                        }
                    )
        path = store.rsga(d)
        text = parse._read(path)
        if text:
            issued = parse.parse_issued_dt(text) or _rsga_issued(d)
            if issued <= q:
                found.append(
                    {
                        "kind": "rsga",
                        "cycle": "2200",
                        "issued_guess": issued.isoformat(),
                        "path": path,
                        "text": text,
                    }
                )
    # live snapshot as a last-resort "now" product
    live = store.live("discussion.txt")
    live_text = parse._read(live)
    if live_text:
        issued = parse.parse_issued_dt(live_text)
        if issued is None or issued <= q + timedelta(minutes=5):
            found.append(
                {
                    "kind": "discussion",
                    "cycle": "live",
                    "issued_guess": issued.isoformat() if issued else None,
                    "path": live,
                    "text": live_text,
                }
            )
    def sort_key(item):
        raw = item.get("issued_guess") or ""
        return raw

    found.sort(key=sort_key, reverse=True)
    # de-dupe by path
    seen = set()
    uniq = []
    for item in found:
        p = str(item["path"])
        if p in seen:
            continue
        seen.add(p)
        uniq.append(item)
    return uniq


def query_discussion(
    when,
    *,
    data_dir=None,
    prefer: str | None = None,
    list_only: bool = False,
) -> dict:
    """prefer: 'discussion' | 'rsga' | None (discussion if present, else RSGA)."""
    store = Store(data_dir)
    q = _dt(when)
    items = candidates(store, q)
    listing = []
    for item in items:
        listing.append(
            {
                "kind": item["kind"],
                "cycle": item["cycle"],
                "issued": item["issued_guess"],
                "path": str(item["path"]),
            }
        )
    if list_only:
        return {"query_time": q.isoformat(), "available": listing}

    chosen = None
    if prefer in {"discussion", "rsga"}:
        for item in items:
            if item["kind"] == prefer:
                chosen = item
                break
    if chosen is None and items:
        chosen = items[0]
    if chosen is None:
        return {
            "query_time": q.isoformat(),
            "product": None,
            "note": "No discussion or RSGA on disk at or before this time. Run swx_download.py.",
            "available": listing,
        }

    parsed = _parse_any(chosen["text"], chosen["kind"])
    src = _src(chosen["path"], chosen["kind"])
    return {
        "query_time": q.isoformat(),
        "product": parsed.get("product"),
        "kind": chosen["kind"],
        "cycle": chosen["cycle"],
        "issued": parsed.get("issued") or chosen["issued_guess"],
        "issued_dt": parsed.get("issued_dt") or chosen["issued_guess"],
        "sections": parsed.get("sections"),
        "probabilities": parsed.get("probabilities") or None,
        "a_indices": parsed.get("a_indices"),
        "f107": parsed.get("f107"),
        "text": parsed.get("text"),
        "source": src,
        "available": listing,
    }
