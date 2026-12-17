"""Перекрёстная калибровка источников L1: ACE vs DSCOVR (2022-2025).

В боевом потоке SWPC переключается между аппаратами; у них разные
систематические смещения. Измеряем их на часовых рядах из
data/warehouse/l1_hourly.pkl (строится скриптом eval_l1_archive.py).

Вывод: data/plots/xcal_l1.json + компактный лог.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PAIRS = (("vsw", "d_vsw", "a_vsw"), ("bz", "d_bz", "a_bz"), ("den", "d_den", "a_den"))


def main() -> None:
    df = pd.read_pickle("data/warehouse/l1_hourly.pkl")
    report = {}
    print("=== ACE vs DSCOVR, часовые значения (только часы с обоими) ===")
    for year in sorted(set(df.index.year)):
        dy = df[df.index.year == year]
        yrep = {}
        for name, dc, ac in PAIRS:
            both = dy[[dc, ac]].dropna()
            if len(both) < 100:
                continue
            diff = both[ac] - both[dc]
            yrep[name] = {
                "n": int(len(both)),
                "corr": float(both[dc].corr(both[ac])),
                "median_diff": float(diff.median()),
                "mae_diff": float(diff.abs().mean()),
            }
        if yrep:
            report[str(year)] = yrep
            parts = []
            for name, m in yrep.items():
                parts.append(f"{name}: n={m['n']} r={m['corr']:.2f} "
                             f"ACE-DSCOVR med={m['median_diff']:+.2f} |d|={m['mae_diff']:.2f}")
            print(f"{year}: " + " | ".join(parts))

    # сводка за весь период
    total = {}
    for name, dc, ac in PAIRS:
        both = df[[dc, ac]].dropna()
        if len(both) < 100:
            continue
        diff = both[ac] - both[dc]
        total[name] = {"n": int(len(both)), "corr": float(both[dc].corr(both[ac])),
                       "median_diff": float(diff.median()), "mae_diff": float(diff.abs().mean())}
    report["all"] = total
    print("все годы:", {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in total.items()})

    # покрытие источников по годам (доля часов с данными)
    cov = {}
    for year in sorted(set(df.index.year)):
        dy = df[df.index.year == year]
        cov[str(year)] = {
            "dscovr": float(dy["d_bz"].notna().mean()),
            "ace": float(dy["a_bz"].notna().mean()) if "a_bz" in dy else None,
        }
    report["coverage"] = cov
    print("покрытие:", {y: {k: (round(v, 2) if v is not None else None) for k, v in c.items()}
                        for y, c in cov.items()})

    Path("data/plots/xcal_l1.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    print("сохранено data/plots/xcal_l1.json")


if __name__ == "__main__":
    main()
