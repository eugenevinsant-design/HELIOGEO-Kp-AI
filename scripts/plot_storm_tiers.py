"""Графики по ярусам бурь и чувствительности к L1-сдвигу.

Вход: data/plots/storm_tiers.json, data/plots/realtime_lag.json
Выход: data/plots/storm_tiers.png
"""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HORIZONS = (3, 6, 10, 24)
TIERS = ["тишина", "активность", "G1-G2", "G3+"]
COLORS = {"тишина": "#4C9F70", "активность": "#E8B54D", "G1-G2": "#E07B39", "G3+": "#C0392B"}


def main() -> None:
    with open("data/plots/storm_tiers.json", encoding="utf-8") as f:
        tiers = json.load(f)
    with open("data/plots/realtime_lag.json", encoding="utf-8") as f:
        lag = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Метрики по ярусам бурь и чувствительность к сдвигу L1→Земля (тест 2024–2025, Chronos-2 hybrid)",
                 fontsize=13, fontweight="bold")

    # --- 1. MAE по ярусам и горизонтам ---
    ax = axes[0][0]
    for t in TIERS:
        ys = [tiers["horizons"][str(h)]["chronos_hybrid"]["by_tier"].get(t, {}).get("mae", np.nan)
              for h in HORIZONS]
        ax.plot(HORIZONS, ys, "o-", color=COLORS[t], label=t, lw=2)
    ax.set_title("MAE по ярусам истинного Kp")
    ax.set_xlabel("горизонт, ч")
    ax.set_ylabel("MAE, ед. Kp")
    ax.set_xticks(HORIZONS)
    ax.grid(alpha=0.3)
    ax.legend()

    # --- 2. Точность при разных допусках (h=3) ---
    ax = axes[0][1]
    x = np.arange(len(TIERS))
    w = 0.35
    for i, key in enumerate(("acc10", "acc15")):
        ys = [tiers["horizons"]["3"]["chronos_hybrid"]["by_tier"].get(t, {}).get(key, np.nan)
              for t in TIERS]
        ax.bar(x + (i - 0.5) * w, ys, w, label=f"±{1.0 if key=='acc10' else 1.5} Kp",
               color=["#2E86AB", "#A8DADC"][i])
    ax.set_title("Точность при узком и широком допуске (h=3 ч)")
    ax.set_xticks(x)
    ax.set_xticklabels(TIERS)
    ax.set_ylabel("доля успешных, %")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.3, axis="y")
    ax.legend()

    # --- 3. Event recall vs FAR для Kp>=5 ---
    ax = axes[1][0]
    rec5 = [tiers["horizons"][str(h)]["chronos_hybrid"]["storm_ge5"]["event"]["recall"] * 100 for h in HORIZONS]
    far5 = [tiers["horizons"][str(h)]["chronos_hybrid"]["storm_ge5"]["event"]["far"] * 100 for h in HORIZONS]
    rec7 = [tiers["horizons"][str(h)]["chronos_hybrid"]["storm_ge7"]["event"]["recall"] * 100 for h in HORIZONS]
    far7 = [tiers["horizons"][str(h)]["chronos_hybrid"]["storm_ge7"]["event"]["far"] * 100 for h in HORIZONS]
    x = np.arange(len(HORIZONS))
    w = 0.2
    ax.bar(x - 1.5 * w, rec5, w, label="recall Kp≥5", color="#E07B39")
    ax.bar(x - 0.5 * w, far5, w, label="FAR Kp≥5", color="#F5C396")
    ax.bar(x + 0.5 * w, rec7, w, label="recall Kp≥7", color="#C0392B")
    ax.bar(x + 1.5 * w, far7, w, label="FAR Kp≥7", color="#E6A8A0")
    ax.set_title("Событийные recall и доля ложных тревог (FAR)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{h} ч" for h in HORIZONS])
    ax.set_ylabel("%")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=9)

    # --- 4. Влияние сдвига L1 на точность и recall ---
    ax = axes[1][1]
    scen = [("d0_omni", "OMNI (база)"), ("d+1_naive", "L1 наивно"),
            ("d+1_corrected", "L1 с учётом сдвига"), ("d-1_stale", "данные на 1 ч старше")]
    for key, label in scen:
        ys = [lag[key].get(str(h), {}).get("acc15", np.nan) for h in HORIZONS]
        ax.plot(HORIZONS, ys, "o-", label=label, lw=2)
    ax.set_title("Точность ±1.5 Kp при сдвиге входа на ±1 ч\n(диапазон лага L1→Земля 30–60 мин)")
    ax.set_xlabel("горизонт, ч")
    ax.set_ylabel("точность ±1.5, %")
    ax.set_xticks(HORIZONS)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig("data/plots/storm_tiers.png", dpi=150)
    print("сохранено data/plots/storm_tiers.png")


if __name__ == "__main__":
    main()
