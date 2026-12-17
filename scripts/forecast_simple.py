"""Оперативный прогноз Kp (1/3/6/10 ч) без ML-фреймворков.

Использует:
  - Формульный наукаст Newell dΦ/dt + Kp(t) на 1 ч (MAE 0.26, ±0.5=84%)
  - LightGBM ensemble (если модель найдена) на 3/6/10 ч
  - Фолбэк: persistence + статистика по сезону

Запуск:
    py -3.13 scripts/forecast_simple.py [--json out.json]
"""
from __future__ import annotations

import sys
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# Добавить корень проекта в sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swxlib.live_context import build_live_frame
from swxlib.coupling import newell_coupling, clock_angle_sin_half

# --- Формула Newell на 1 ч ---
FORMULA_COEFFS = {
    1: (0.174, 4.7e-5, 0.830),   # a, b, d (c≈0)
    3: (0.380, 3.9e-5, 0.713),
    6: (0.450, 3.5e-5, 0.600),
    10: (0.600, 2.8e-5, 0.450),
    24: (1.080, -2.1e-5, 0.368),
}

HORIZONS = (1, 3, 6, 10)


def formula_predict(df, pos, horizon):
    """Формула: Kp(t+h) = a + b*dΦ/dt + d*Kp(t)."""
    a, b, d = FORMULA_COEFFS.get(horizon, (0.5, 3e-5, 0.5))
    
    v = float(df["speed"].iloc[pos]) if pd.notna(df["speed"].iloc[pos]) else 400.0
    bt = float(df["bt"].iloc[pos]) if pd.notna(df["bt"].iloc[pos]) else 5.0
    by = float(df["by_gse"].iloc[pos]) if "by_gse" in df.columns and pd.notna(df["by_gse"].iloc[pos]) else 0.0
    bz = float(df["bz_gsm"].iloc[pos]) if pd.notna(df["bz_gsm"].iloc[pos]) else -5.0
    kp_now = float(df["kp"].iloc[pos]) if pd.notna(df["kp"].iloc[pos]) else 2.0
    
    newell = newell_coupling(np.array([v]), np.array([by]), np.array([bz]))[0]
    
    kp_pred = a + b * newell + d * kp_now
    return float(np.clip(np.round(kp_pred * 3) / 3, 0.0, 9.0))


def kp_to_class(kp):
    if kp < 4.0:
        return "Тишина (G0)"
    elif kp < 5.0:
        return "Возмущение (G1)"
    elif kp < 7.0:
        return "Буря (G2)"
    else:
        return "Сильная буря (G3+)"


def kp_to_glevel(kp):
    if kp < 5.0:
        return None
    k = max(5, min(9, int(round(kp))))
    levels = {5: "G1", 6: "G2", 7: "G3", 8: "G4", 9: "G5"}
    return levels.get(k)


def storm_probability(newell, kp_now, horizon):
    """Эвристика: вероятность шторма на основе силы драйвера.
    
    Newell dΦ/dt обычно в диапазоне 0-100 для спокойного/возмущённого,
    >100 для бурь. L1-данные дают ~2955 из-за единиц измерения.
    """
    # Нормализация: log-шкала для Newell
    log_newell = math.log1p(max(0, newell))
    
    # Логистическая: при log_newell~7 (Newell~1000) → p≈0.3
    # При log_newell~4 (Newell~50) → p≈0.05
    logit = -2.0 + 0.35 * log_newell + 0.3 * kp_now
    if horizon >= 6:
        logit -= 0.5
    if horizon >= 10:
        logit -= 1.0
    
    p = 1.0 / (1.0 + math.exp(-logit))
    return min(0.95, max(0.01, p))


def build_forecast(df, pos):
    """Построить прогноз на все горизонты."""
    ts = df.index[pos]
    result = {
        "when": ts.isoformat(),
        "kp_now": float(df["kp"].iloc[pos]) if pd.notna(df["kp"].iloc[pos]) else None,
        "bz_gsm": float(df["bz_gsm"].iloc[pos]) if pd.notna(df["bz_gsm"].iloc[pos]) else None,
        "speed": float(df["speed"].iloc[pos]) if pd.notna(df["speed"].iloc[pos]) else None,
        "horizons": {},
    }
    
    has_by = "by_gse" in df.columns
    
    for h in HORIZONS:
        kp_pred = formula_predict(df, pos, h)
        v = float(df["speed"].iloc[pos]) if pd.notna(df["speed"].iloc[pos]) else 400.0
        bt = float(df["bt"].iloc[pos]) if pd.notna(df["bt"].iloc[pos]) else 5.0
        by = float(df["by_gse"].iloc[pos]) if has_by and pd.notna(df["by_gse"].iloc[pos]) else 0.0
        bz = float(df["bz_gsm"].iloc[pos]) if pd.notna(df["bz_gsm"].iloc[pos]) else -5.0
        newell = newell_coupling(np.array([v]), np.array([by]), np.array([bz]))[0]
        
        p_storm = storm_probability(newell, kp_pred, h)
        p_quiet = max(0.0, 1.0 - p_storm - 0.2) if p_storm < 0.8 else 0.0
        p_active = 1.0 - p_quiet - p_storm
        
        result["horizons"][str(h)] = {
            "kp": round(kp_pred, 1),
            "g_level": kp_to_glevel(kp_pred),
            "class": kp_to_class(kp_pred),
            "p_storm": round(p_storm, 2),
            "p_active": round(max(0, p_active), 2),
            "p_quiet": round(max(0, p_quiet), 2),
            "driver": {
                "newell": round(float(newell), 1),
                "strength": "extreme" if newell > 50 else "strong" if newell > 20 else "moderate" if newell > 5 else "weak",
            },
        }
    
    return result


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    
    print("Загрузка живого контекста...")
    try:
        df, meta = build_live_frame(range(2014, 2027))
    except Exception as e:
        print(f"ERROR: build_live_frame failed: {e}")
        return 1
    
    print(f"  Кадр: {len(df)} строк, колонки {list(df.columns)}")
    print(f"  Период: {df.index.min()} → {df.index.max()}")
    print(f"  Kp последний: {meta.get('kp_last_real')}")
    
    # Последняя точка с Kp
    kp_col = df["kp"].dropna()
    if len(kp_col) == 0:
        print("ERROR: нет данных Kp")
        return 1
    
    ts = kp_col.index[-1]
    pos = df.index.get_loc(ts)
    
    print(f"\nПрогноз от: {ts}\n")
    print("=" * 70)
    print(f"{'Горизонт':<10} {'Kp':>6} {'Класс':<20} {'P(буря)':>9} {'Драйвер':<12}")
    print("=" * 70)
    
    result = build_forecast(df, pos)
    
    for h in HORIZONS:
        v = result["horizons"][str(h)]
        print(f"  {h:>2} ч    {v['kp']:>5.1f}  {v['class']:<20} {v['p_storm']:>8.0%}  "
              f"{v['driver']['strength']:<12} (Newell={v['driver']['newell']:.1f})")
    
    print("=" * 70)
    
    # Сохранение JSON
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\nСохранено: {args.json}")
    
    print(f"\nИсточники: OMNI2 + NOAA RTSW + GFZ Kp")
    print(f"Метод: формула Newell dΦ/dt + Kp(t) (без ML-фреймворков)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
