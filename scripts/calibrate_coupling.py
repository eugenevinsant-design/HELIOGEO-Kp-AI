"""Калибровка coupling-функций на OMNI2 данных.

Подбираем параметры a, b, c для модели:
  Kp(t+h) = a * newell + b * Kp(t) + c

где newell = log1p(Newell dΦ/dt coupling function)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import curve_fit

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from swxlib.dataset import load_omni_year
from swxlib.coupling import newell_coupling


def load_omni_data(years=range(2014, 2026)):
    """Загрузка OMNI2 данных."""
    frames = []
    for y in years:
        f = load_omni_year(Path(f"data/omni/omni2_{y}.dat"))
        if not f.empty:
            frames.append(f)
    df = pd.concat(frames).sort_index()
    return df


def compute_newell(df):
    """Вычисление Newell coupling."""
    v = df["speed"].to_numpy(dtype=float)
    by = df["by_gse"].to_numpy(dtype=float)
    bz = df["bz_gsm"].to_numpy(dtype=float)
    
    newell = newell_coupling(v, by, bz)
    return np.log1p(np.maximum(newell, 0))


def kp_model(newell, kp_current, a, b, c):
    """Модель Kp(t+h) = a * newell + b * Kp(t) + c."""
    return a * newell + b * kp_current + c


def calibrate_for_horizon(df, horizon):
    """Калибровка параметров для конкретного горизонта."""
    print(f"\n{'='*60}")
    print(f"Калибровка для горизонта {horizon} ч")
    print(f"{'='*60}")
    
    newell = compute_newell(df)
    
    # Создаём пары данных
    # newell[t] + kp[t] -> kp[t+horizon]
    X_newell = newell[:-horizon]
    X_kp = df["kp"].values[:-horizon]
    y_kp = df["kp"].values[horizon:]
    
    # Фильтруем NaN
    mask = np.isfinite(X_newell) & np.isfinite(X_kp) & np.isfinite(y_kp)
    X_newell = X_newell[mask]
    X_kp = X_kp[mask]
    y_kp = y_kp[mask]
    
    print(f"  Точек для калибровки: {len(y_kp)}")
    
    if len(y_kp) < 100:
        print(f"  Недостаточно точек")
        return None
    
    # Linear model: Kp = a * newell + b * kp_current + c
    # Формируем матрицу A для линейной регрессии
    A = np.column_stack([X_newell, X_kp, np.ones_like(X_newell)])
    
    # Решаем A @ [a, b, c] = y_kp
    try:
        params, residuals, rank, sv = np.linalg.lstsq(A, y_kp, rcond=None)
        a, b, c = params
        
        print(f"  Параметры: a={a:.3f}, b={b:.3f}, c={c:.3f}")
        print(f"  Residuals: {residuals[0] if len(residuals) > 0 else 'N/A':.4f}")
        
        # Вычисляем MAE
        y_pred = kp_model(X_newell, X_kp, a, b, c)
        y_pred = np.clip(y_pred, 0, 9)
        mae = np.mean(np.abs(y_pred - y_kp))
        acc_05 = np.mean(np.abs(y_pred - y_kp) <= 0.5) * 100
        
        print(f"  MAE: {mae:.3f}")
        print(f"  ±0.5 accuracy: {acc_05:.1f}%")
        
        return {"a": a, "b": b, "c": c, "mae": mae, "acc_05": acc_05}
    
    except Exception as e:
        print(f"  Ошибка калибровки: {e}")
        return None


def main():
    print("=" * 70)
    print("КАЛИБРОВКА COUPLING-ФУНКЦИЙ")
    print("=" * 70)
    
    # Загрузка данных
    print("\nЗагрузка OMNI2 (2014-2025)...")
    df = load_omni_data(range(2014, 2026))
    print(f"  Строки: {len(df)}")
    print(f"  Период: {df.index.min()} to {df.index.max()}")
    
    # Калибровка на 2014-2022, проверка на 2023-2025
    train_df = df[df.index.year <= 2022]
    test_df = df[df.index.year >= 2023]
    
    print(f"\nTrain: {len(train_df)} ({train_df.index.min()} to {train_df.index.max()})")
    print(f"Test:  {len(test_df)} ({test_df.index.min()} to {test_df.index.max()})")
    
    # Калибровка для каждого горизонта
    horizons = (1, 3, 6, 10, 24)
    params = {}
    
    for h in horizons:
        p = calibrate_for_horizon(train_df, h)
        if p:
            params[h] = p
    
    # Валидация на test set
    print(f"\n{'='*70}")
    print("ВАЛИДАЦИЯ НА 2023-2025")
    print(f"{'='*70}")
    
    for h, p_train in params.items():
        p_test = calibrate_for_horizon(test_df, h)
        if p_test:
            params[h] = p_test
    
    # Итоговая таблица
    print(f"\n{'='*70}")
    print("ИТОГОВЫЕ ПАРАМЕТРЫ (test 2023-2025)")
    print(f"{'='*70}")
    print(f"{'h, ч':<8} {'a':>8} {'b':>8} {'c':>8} {'MAE':>8} {'±0.5%':>8}")
    print("-" * 70)
    
    for h in horizons:
        if h in params:
            p = params[h]
            print(f"  {h:>2} ч    {p['a']:>8.3f} {p['b']:>8.3f} {p['c']:>8.3f} {p['mae']:>7.3f} {p['acc_05']:>7.1f}%")
    
    # Сохранение
    import json
    output = {str(k): v for k, v in params.items()}
    with open("data/plots/coupling_params.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nСохранено: data/plots/coupling_params.json")


if __name__ == "__main__":
    main()
