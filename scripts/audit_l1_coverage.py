"""Аудит покрытия L1 (DSCOVR/ACE/merged) по каналам, годам и источникам.

Читает/собирает data/warehouse/l1_hourly.pkl (через eval_l1_archive.build_l1_hourly).
Считает по каналам bz/vsw/den:
  - доля не-NaN часов;
  - максимальная непрерывная дыра (часы);
  - покрытие по годам;
  - переключения источник DSCOVR->ACE по m_bz (смена "d_*"->"a_*").
Пишет data/plots/l1_audit.json.

Пример:
    py -3.13 scripts/audit_l1_coverage.py
    py -3.13 scripts/audit_l1_coverage.py --max-gap 6
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.eval_l1_archive import build_l1_hourly

OUT = Path("data/plots/l1_audit.json")


def max_gap_hours(mask: pd.Series) -> int:
    """Максимальная непрерывная серия False (дыра) в часах."""
    if mask.empty or mask.all():
        return 0
    m = (~mask.fillna(False)).astype(int).to_numpy()
    best = cur = 0
    for v in m:
        if v:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return int(best)


def coverage_by_year(series: pd.Series) -> dict:
    out = {}
    for y, sub in series.groupby(series.index.year):
        out[str(int(y))] = round(float(sub.notna().mean() * 100), 2)
    return out


def source_switches(m: pd.DataFrame) -> int:
    """Число переходов между наличием d_bz и a_bz (DSCOVR<->ACE)."""
    if "d_bz" not in m.columns or "a_bz" not in m.columns:
        return 0
    d = m["d_bz"].notna().to_numpy()
    a = m["a_bz"].notna().to_numpy()
    tag = np.where(d, 1, np.where(a, 2, 0))
    tag = tag[tag != 0]
    if len(tag) < 2:
        return 0
    return int((tag[1:] != tag[:-1]).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-gap", type=int, default=6, help="порог допустимой дыры, ч")
    args = ap.parse_args()

    l1 = build_l1_hourly()
    report = {
        "rows": int(len(l1)),
        "start": str(l1.index.min()),
        "end": str(l1.index.max()),
        "max_gap_allowed_h": args.max_gap,
        "source_switches": source_switches(l1),
        "channels": {},
    }

    for name, col in (("bz", "m_bz"), ("vsw", "m_vsw"), ("den", "m_den")):
        if col not in l1.columns:
            continue
        s = l1[col]
        gap = max_gap_hours(s.notna())
        report["channels"][name] = {
            "coverage_pct": round(float(s.notna().mean() * 100), 2),
            "max_gap_h": gap,
            "gap_ok": bool(gap <= args.max_gap),
            "by_year_pct": coverage_by_year(s),
        }

    per_source = {}
    for src, cols in (("dscovr", ("d_bz", "d_vsw", "d_den")), ("ace", ("a_bz", "a_vsw", "a_den"))):
        if all(c in l1.columns for c in cols):
            per_source[src] = {c: round(float(l1[c].notna().mean() * 100), 2) for c in cols}
    report["per_source_pct"] = per_source

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
