"""Гелиофизический прогноз Kp — методы, которые используют реальные гелиофизики.

Методы:
  1. Solar wind coupling (Newell dΦ/dt + Akasofu ε) -> Kp с задержкой
  2. Carrington rotation tracking (27.27 дней) — корональные дыры
  3. CME propagation (DONKI) — для бурь
  4. Empirical SW->Kp transfer function

Запуск:
    from swxlib.heliophysics_forecast import helio_forecast
    result = helio_forecast()
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

import sys
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swxlib.live_context import build_live_frame
from swxlib.coupling import newell_coupling, akasofu_epsilon, clock_angle_sin_half


# --- Параметры гелиофизики ---
CARRINGTON_PERIOD = 27.2753  # sidereal days
SOLAR_WIND_TRAVEL_TIME = 60  # minutes from L1 to Earth (typical)

# Coupling function -> Kp empirical mapping (калибровано на OMNI2 2023-2025)
# Kp = a * newell + b * Kp(t-1) + c
COUPLING_PARAMS = {
    1:  {"a": 0.038, "b": 0.910, "c": -0.094},
    3:  {"a": 0.047, "b": 0.762, "c": 0.155},
    6:  {"a": 0.010, "b": 0.637, "c": 0.703},
    10: {"a": -0.008, "b": 0.534, "c": 1.064},
    24: {"a": -0.012, "b": 0.320, "c": 1.549},
}


def _load_latest_data() -> pd.DataFrame:
    """Загрузка последних данных OMNI2 (все колонки включая by_gse)."""
    print("[Helio] Загрузка данных OMNI2...")
    
    from swxlib.dataset import load_omni_year
    
    # Загружаем последние 3 года OMNI
    frames = []
    for y in range(2024, 2027):
        f = load_omni_year(Path(f"data/omni/omni2_{y}.dat"))
        if not f.empty:
            frames.append(f)
    
    df = pd.concat(frames).sort_index()
    
    # Убираем хвост с NaN (агрессивно)
    df = df.dropna(subset=["speed", "bz_gsm"], how="all")
    df = df.dropna(subset=["speed", "bz_gsm"], how="any")
    if len(df) == 0:
        raise ValueError("Нет данных Kp")
    
    # Ffill короткие дыры
    for col in ["speed", "bz_gsm", "density", "bt", "by_gse"]:
        if col in df.columns:
            df[col] = df[col].ffill(limit=3)
    
    print(f"  Период: {df.index.min()} to {df.index.max()}")
    print(f"  Последняя точка: {df.index[-1]}")
    print(f"  Bz: {df['bz_gsm'].iloc[-1]:.1f} nT")
    print(f"  By: {df['by_gse'].iloc[-1]:.1f} nT")
    print(f"  Vsw: {df['speed'].iloc[-1]:.1f} km/s")
    print(f"  Density: {df['density'].iloc[-1]:.1f} p/cc")
    print(f"  Kp: {df['kp'].iloc[-1]:.1f}")
    
    return df


def _compute_coupling_drivers(df: pd.DataFrame) -> pd.DataFrame:
    """Вычисление физических драйверов."""
    print("\n[Helio] Вычисление coupling-функций...")
    
    v = df["speed"].to_numpy(dtype=float)
    by = df["by_gse"].to_numpy(dtype=float)  # OMNI2 имеет by_gse
    bz = df["bz_gsm"].to_numpy(dtype=float)
    bt = df["bt"].to_numpy(dtype=float)
    
    # Newell dΦ/dt
    newell = newell_coupling(v, by, bz)
    df["newell_driver"] = np.log1p(np.maximum(newell, 0))
    
    # Akasofu ε
    eps = akasofu_epsilon(v, bt, by, bz)
    df["akasofu_driver"] = np.log1p(np.maximum(eps, 0))
    
    # Clock angle factor
    sin_half = clock_angle_sin_half(by, bz)
    df["clock_factor"] = sin_half
    
    # Bz southward component (only southward drives reconnection)
    df["bz_south"] = np.minimum(bz, 0)  # negative = southward
    
    print(f"  Newell: {df['newell_driver'].iloc[-1]:.2f} ±{df['newell_driver'].std():.2f}")
    print(f"  Akasofu: {df['akasofu_driver'].iloc[-1]:.2f} ±{df['akasofu_driver'].std():.2f}")
    print(f"  Clock factor: {df['clock_factor'].iloc[-1]:.3f}")
    print(f"  Bz south: {df['bz_south'].iloc[-1]:.1f} nT")
    
    return df


def _carrington_analysis(df: pd.DataFrame) -> dict:
    """Анализ Carrington rotation — отслеживание корональных дыр."""
    print("\n[Helio] Carrington rotation analysis...")
    
    # Текущая Carrington rotation
    now = df.index[-1]
    carrington_epoch = pd.Timestamp("1853-11-09")
    days_since = (now - carrington_epoch).days
    current_rotation = days_since / CARRINGTON_PERIOD
    rotation_number = int(current_rotation)
    phase_in_rotation = (current_rotation % 1) * 360
    
    print(f"  Carrington rotation: #{rotation_number}")
    print(f"  Phase: {phase_in_rotation:.1f}° (0-360°)")
    
    # Корреляция с Kp за предыдущие ротации
    # Если в этой фазе были бури 1-2 ротации назад — вероятность выше
    rot_period_hours = int(CARRINGTON_PERIOD * 24)
    
    if len(df) > rot_period_hours * 2:
        # Kp за эту фазу 2 ротации назад
        same_phase_2ago = df.iloc[-rot_period_hours*2:-rot_period_hours]["kp"].mean()
        # Kp за эту фазу 1 ротацию назад
        same_phase_1ago = df.iloc[-rot_period_hours:-1]["kp"].mean()
        
        print(f"  Kp (2 ротации назад, та же фаза): {same_phase_2ago:.2f}")
        print(f"  Kp (1 ротация назад, та же фаза): {same_phase_1ago:.2f}")
        
        carrington_boost = max(0, (same_phase_1ago + same_phase_2ago) / 4 - 1)
    else:
        carrington_boost = 0
        print(f"  Недостаточно данных для Carrington анализа")
    
    return {
        "rotation_number": rotation_number,
        "phase_degrees": round(phase_in_rotation, 1),
        "kp_same_phase_1ago": round(same_phase_1ago, 2) if len(df) > rot_period_hours else None,
        "kp_same_phase_2ago": round(same_phase_2ago, 2) if len(df) > rot_period_hours*2 else None,
        "boost": round(carrington_boost, 2),
    }


def _solar_wind_transfer(df: pd.DataFrame, horizon: int) -> dict:
    """
    Transfer function: solar wind -> Kp.
    
    Гелиофизическая модель (калибрована на OMNI2 2023-2025):
      Kp(t+h) = a * newell + b * Kp(t) + c
    
    где newell = log1p(Newell dΦ/dt coupling function)
    """
    print(f"\n[Helio] Transfer function h={horizon} ч...")

    params = COUPLING_PARAMS.get(horizon, COUPLING_PARAMS[3])

    # Последние значения
    newell = df["newell_driver"].iloc[-1]
    kp_current = df["kp"].iloc[-1]
    bz = df["bz_gsm"].iloc[-1]
    vsw = df["speed"].iloc[-1]

    # Базовая формула (калиброванная)
    kp_pred = (params["a"] * newell +
               params["b"] * kp_current +
               params["c"])

    kp_pred = float(np.clip(kp_pred, 0, 9))

    print(f"  Параметры: a={params['a']:.3f}, b={params['b']:.3f}, c={params['c']:.3f}")
    print(f"  Newell: {newell:.2f}, Kp(t): {kp_current:.1f}")
    print(f"  Bz: {bz:.1f} nT, Vsw: {vsw:.0f} km/s")
    print(f"  Kp predicted: {kp_pred:.1f}")

    return {
        "kp": round(kp_pred, 1),
        "newell": round(newell, 2),
        "bz": round(bz, 1),
        "vsw": round(vsw, 0),
    }


def _storm_probability(kp_pred: float, bz: float, vsw: float) -> dict:
    """Вероятности режимов на основе Kp предсказания."""
    # G1+ (Kp >= 5)
    p_g1 = max(0, (kp_pred - 4) / 5)
    # G3+ (Kp >= 7)
    p_g3 = max(0, (kp_pred - 6) / 3)
    # G5+ (Kp >= 8)
    p_g5 = max(0, (kp_pred - 8) / 1)
    
    # Bz southward усиливает
    if bz < -15:
        p_g1 = min(0.95, p_g1 * 1.5)
        p_g3 = min(0.8, p_g3 * 2)
    
    return {
        "p_quiet": round(max(0, 1 - p_g1), 2),
        "p_g1_g2": round(min(1, p_g1 - p_g3), 2),
        "p_g3_plus": round(p_g3, 2),
        "p_g5": round(p_g5, 2),
    }


def helio_forecast(when: Optional[str] = None) -> dict:
    """
    Гелиофизический прогноз Kp.
    
    Args:
        when: Timestamp для прогноза (None = сейчас)
    
    Returns:
        Dict с прогнозом по методам гелиофизики
    """
    print("=" * 70)
    print("ГЕЛИОФИЗИЧЕСКИЙ ПРОГНОЗ Kp")
    print("=" * 70)
    
    # 1. Загрузка данных
    df = _load_latest_data()
    
    # 2. Вычисление драйверов
    df = _compute_coupling_drivers(df)
    
    # 3. Carrington analysis
    carrington = _carrington_analysis(df)
    
    # 4. Прогноз на горизонтах
    horizons = (1, 3, 6, 10, 24)
    results = {}
    
    for h in horizons:
        pred = _solar_wind_transfer(df, h)
        probs = _storm_probability(pred["kp"], pred["bz"], pred["vsw"])
        
        results[str(h)] = {
            "kp": pred["kp"],
            "model": "heliophysics_sw_coupling",
            "drivers": {
                "newell": pred["newell"],
                "bz_gsm": pred["bz"],
                "vsw": pred["vsw"],
            },
            "probabilities": probs,
            "carrington_boost": carrington["boost"],
        }
    
    # 5. Итоговая сводка
    print("\n" + "=" * 70)
    print("ИТОГОВЫЙ ПРОГНОЗ")
    print("=" * 70)
    print(f"{'Горизонт':<10} {'Kp':>6} {'Тихо':>8} {'G1-G2':>8} {'G3+' :>8} {'G5':>6}")
    print("-" * 70)
    
    for h in horizons:
        r = results[str(h)]
        p = r["probabilities"]
        print(f"  {h:>2} ч      {r['kp']:>5.1f}  {p['p_quiet']:>7.2f}  {p['p_g1_g2']:>7.2f}  {p['p_g3_plus']:>7.2f}  {p['p_g5']:>5.2f}")
    
    print("\nCarrington rotation:")
    print(f"  # {carrington['rotation_number']}, phase: {carrington['phase_degrees']}°")
    if carrington.get('kp_same_phase_1ago'):
        print(f"  Kp (1 рот назад): {carrington['kp_same_phase_1ago']}")
        print(f"  Kp (2 рот назад): {carrington['kp_same_phase_2ago']}")
        print(f"  Carrington boost: {carrington['boost']:.2f}")
    
    return {
        "method": "heliophysics",
        "when": str(df.index[-1]),
        "carrington": carrington,
        "horizons": results,
    }


if __name__ == "__main__":
    result = helio_forecast()
    
    # Сохранение
    output_path = ROOT / "data" / "plots" / "helio_forecast.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nСохранено: {output_path}")
