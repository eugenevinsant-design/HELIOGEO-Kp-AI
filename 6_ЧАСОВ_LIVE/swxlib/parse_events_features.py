"""Извлечение предвестников бурь из NCEI events (2024-2025).

Типы строк в events:
  XRA  — рентгеновская вспышка, Particulars = класс (M1.3, X2.0, C9.8)
  FLA  — оптическая вспышка (SF, 1N...)
  RSP  — радио-всплеск; Type II в Particulars = признак CME
  DSF  — disappearing solar filament = признак CME

Возвращает по часам признаки:
  x_flare_24h, m_flare_24h, c_class_24h — были ли вспышки за 24 ч
  cme_signal_24h — Type II / DSF за 24 ч
  flare_max_xray_24h — максимальный класс XRA за 24 ч
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

XRA_RE = re.compile(r"^[ABCMX]\d\.\d$")


def _parse_hm(tok: str):
    """HHMM или AHHMM -> (hour, minute); None если ////."""
    tok = tok.strip()
    if tok.startswith("A"):
        tok = tok[1:]
    if not tok.isdigit() or len(tok) < 4:
        return None
    return int(tok[:2]), int(tok[2:4])


def _xray_value(cls: str) -> float:
    """Класс вспышки -> число: C=1e-6, M=1e-5, X=1e-4 * коэффициент."""
    try:
        letter = cls[0]
        num = float(cls[1:])
    except (IndexError, ValueError):
        return 0.0
    scale = {"A": 1e-8, "B": 1e-7, "C": 1e-6, "M": 1e-5, "X": 1e-4}
    return scale.get(letter, 0.0) * num


def parse_day(path: Path) -> list[dict]:
    """Вернуть события дня: [{time, kind, cls, value}]"""
    if not path.exists():
        return []
    text = path.read_text(errors="ignore")
    date = None
    for line in text.splitlines():
        if line.startswith(":Date:"):
            parts = line.split()
            date = datetime(int(parts[1]), int(parts[2]), int(parts[3]), tzinfo=timezone.utc)
            break
    if date is None:
        return []

    events = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#") or line.startswith(":"):
            continue
        parts = line.split()
        if len(parts) < 8:
            continue
        # begin — обычно parts[1]; тип — где-то в parts[5..7]
        begin = _parse_hm(parts[1])
        if begin is None:
            continue
        kind = None
        cls = None
        value = 0.0
        particulars = ""
        for i, p in enumerate(parts):
            if p in ("XRA", "FLA", "RSP", "DSF", "CTM"):
                kind = p
                particulars = " ".join(parts[i + 1:])
                break
        if kind is None:
            continue
        if kind == "XRA":
            for tok in parts:
                if XRA_RE.match(tok):
                    cls = tok
                    value = _xray_value(tok)
                    break
        ts = date.replace(hour=begin[0], minute=begin[1])
        events.append({"time": ts, "kind": kind, "cls": cls, "value": value, "particulars": particulars})
    return events


def build_hourly_features(root: Path, start: str, end: str) -> pd.DataFrame:
    """Собрать часовые признаки предвестников за диапазон."""
    lo = pd.Timestamp(start)
    hi = pd.Timestamp(end)
    idx = pd.date_range(lo, hi, freq="h")
    rows = []
    d = lo.to_pydatetime()
    while d <= hi.to_pydatetime():
        p = root / f"{d:%Y}" / f"{d:%Y%m%d}events.txt"
        rows.extend(parse_day(p))
        d += timedelta(days=1)
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(index=idx)

    df["time"] = pd.to_datetime(df["time"]).dt.tz_localize(None)
    out = pd.DataFrame(index=idx)

    # X- и M-вспышки за 24 ч
    for letter in ("X", "M"):
        mask = df["cls"].fillna("").str.startswith(letter)
        times = df.loc[mask, "time"]
        col = pd.Series(0.0, index=idx)
        for t in times:
            col.loc[(idx >= t) & (idx < t + pd.Timedelta(hours=24))] += 1
        out[f"{letter.lower()}_flare_24h"] = col

    # CME-сигнал: Type II в RSP/CTM или DSF
    cme_mask = df["kind"].isin(["DSF"]) | (
        df["kind"].isin(["RSP", "CTM"]) & df["particulars"].str.contains("II", na=False)
    )
    cme_times = df.loc[cme_mask, "time"]
    cme_col = pd.Series(0.0, index=idx)
    for t in cme_times:
        cme_col.loc[(idx >= t) & (idx < t + pd.Timedelta(hours=24))] += 1
    out["cme_signal_24h"] = cme_col

    # максимальный класс XRA за 24 ч
    max_col = pd.Series(0.0, index=idx)
    for _, row in df[df["kind"] == "XRA"].iterrows():
        t = row["time"]
        val = row["value"]
        win = (idx >= t) & (idx < t + pd.Timedelta(hours=24))
        max_col.loc[win] = np.maximum(max_col.loc[win], val)
    out["flare_max_xray_24h"] = max_col

    return out
