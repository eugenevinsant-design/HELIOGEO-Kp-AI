"""Аудит заполненности признаков OMNI по годам.

Пропуски OMNI — это fill-значения вида 999.99, 9999.99, -999.9 и т.п.
Признак проходит, если доля валидных значений >= порога (по умолчанию 95%).
"""

from __future__ import annotations

import argparse
from pathlib import Path

# Индексы колонок OMNI2 (0-based) — те же, что в swxlib.parse.OMNI
OMNI = {
    "bt": 8,
    "bx_gse": 12,
    "by_gse": 13,
    "bz_gsm": 16,
    "density": 23,
    "speed": 24,
    "kp10": 38,
    "dst": 40,
}

FILL_ABS = 9999.0


def is_valid(value: str) -> bool:
    try:
        v = float(value)
    except ValueError:
        return False
    return not (v >= FILL_ABS or v <= -FILL_ABS)


def audit(years: range, root: Path, threshold: float) -> dict[str, float]:
    counts = {k: 0 for k in OMNI}
    total = 0
    for year in years:
        path = root / "omni" / f"omni2_{year}.dat"
        if not path.exists():
            continue
        for line in path.read_text(errors="ignore").splitlines():
            parts = line.split()
            if len(parts) < 42:
                continue
            try:
                int(parts[0]), int(parts[1]), int(parts[2])
            except ValueError:
                continue
            total += 1
            for name, idx in OMNI.items():
                if idx < len(parts) and is_valid(parts[idx]):
                    counts[name] += 1
    if total == 0:
        return {}
    result = {k: counts[k] * 100.0 / total for k in OMNI}
    print(f"total rows: {total}")
    for name, pct in result.items():
        status = "OK" if pct >= threshold else "DROP"
        print(f"{name:10s} {pct:6.2f}%  {status}")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="start", type=int, default=2014)
    parser.add_argument("--to", dest="end", type=int, default=2025)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--threshold", type=float, default=95.0)
    args = parser.parse_args(argv)
    audit(range(args.start, args.end + 1), Path(args.data_dir), args.threshold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
