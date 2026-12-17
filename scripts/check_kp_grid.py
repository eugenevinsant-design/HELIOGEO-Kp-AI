"""Диагностика сетки Kp в OMNI: часовой повтор 3-часового индекса."""

import pandas as pd

from swxlib.dataset import load_omni_year


def main() -> None:
    frames = [load_omni_year(pd.io.common.Path(f"data/omni/omni2_{y}.dat")) for y in range(2014, 2026)]
    df = pd.concat([f for f in frames if not f.empty]).sort_index()
    kp = df["kp"]

    changes = (kp != kp.shift(1)).sum()
    print(f"hours total: {len(kp)}")
    print(f"kp changes per step: {changes} ({changes / len(kp) * 100:.2f}% of rows)")
    print(f"unique kp values: {kp.nunique()}")
    print(f"kp value set: {sorted(kp.dropna().unique())}")

    print("\nhorizon target equality (share of rows where equal):")
    for a, b in [(3, 6), (3, 10), (6, 10), (10, 24)]:
        ta, tb = kp.shift(-a), kp.shift(-b)
        both = ta.notna() & tb.notna()
        share = (ta[both] == tb[both]).mean() * 100
        print(f"  t+{a} == t+{b}: {share:5.2f}%")


if __name__ == "__main__":
    main()
