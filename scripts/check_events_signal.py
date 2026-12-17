"""Проверка сигнала предвестников из events.

Строит часовые фичи за 2024-2025 и смотрит:
  - корреляцию с Kp на 6/10/24 ч;
  - средний Kp через N часов при наличии предвестника vs без.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from swxlib.dataset import build_kp_dataset
from swxlib.parse_events_features import build_hourly_features


def main() -> None:
    feats = build_hourly_features(
        root=pd.io.common.Path("data/warehouse/events"),
        start="2024-01-01", end="2025-12-30",
    )
    print(f"features: {len(feats)} часов, колонки: {list(feats.columns)}")

    df = build_kp_dataset(range(2024, 2026), horizons=(6, 10, 24), lags=None)
    kp = df["kp"]

    merged = feats.join(kp, how="inner")
    print(f"пересечение: {len(merged)} часов")

    for h in (6, 10, 24):
        merged[f"kp_t{h}"] = merged["kp"].shift(-h)

    print("\nкорреляция фич с будущим Kp:")
    for col in feats.columns:
        for h in (6, 10, 24):
            sub = merged[[col, f"kp_t{h}"]].dropna()
            if len(sub) > 10 and sub[col].std() > 0:
                c = sub[col].corr(sub[f"kp_t{h}"])
                print(f"  {col:20s} h={h:2d}: corr={c:+.3f}")

    print("\nсредний Kp при наличии предвестника vs без (h=24):")
    for col in feats.columns:
        sub = merged[[col, "kp_t24"]].dropna()
        has = sub[sub[col] > 0]["kp_t24"]
        no = sub[sub[col] == 0]["kp_t24"]
        if len(has) > 5 and len(no) > 5:
            print(f"  {col:20s}: есть={has.mean():.2f} (n={len(has)})  нет={no.mean():.2f} (n={len(no)})  разница={has.mean()-no.mean():+.2f}")


if __name__ == "__main__":
    main()
