"""Финальный улучшенный прогноз Kp — Linear + LightGBM Ensemble.

Запуск:
    py scripts/forecast_enhanced.py
    
Или из Python:
    from swxlib.enhanced_predictor import EnhancedKpPredictor
    predictor = EnhancedKpPredictor()
    result = predictor.predict(df)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from swxlib.enhanced_predictor import EnhancedKpPredictor
from swxlib.dataset import load_omni_year


def main():
    print("=" * 70)
    print("УЛУЧШЕННЫЙ ПРОГНОЗ Kp — ENSEMBLE (Linear + LightGBM)")
    print("=" * 70)
    
    # Загружаем модель
    print("\n[1/3] Загрузка модели...")
    predictor = EnhancedKpPredictor(train_from_scratch=False)
    print(f"  Модель: {predictor.lgbm_models} моделей")
    
    # Загружаем данные
    print("\n[2/3] Загрузка OMNI2 (2024-2025)...")
    df = None
    for y in range(2024, 2026):
        f = load_omni_year(ROOT / "data" / "omni" / f"omni2_{y}.dat")
        if f is not None and not f.empty:
            if df is None:
                df = f
            else:
                df = pd.concat([df, f])
    
    if df is None:
        print("  Ошибка: нет данных OMNI")
        return
    
    df = df.sort_index()
    # Убираем хвост с NaN
    df = df.dropna(subset=["speed", "bz_gsm"], how="all")
    df = df.ffill(limit=3)
    
    print(f"  Строки: {len(df)}")
    print(f"  Период: {df.index.min()} to {df.index.max()}")
    print(f"\nТекущие условия:")
    print(f"  Bz: {df['bz_gsm'].iloc[-1]:.1f} nT")
    print(f"  By: {df['by_gse'].iloc[-1]:.1f} nT")
    print(f"  Vsw: {df['speed'].iloc[-1]:.0f} km/s")
    print(f"  Density: {df['density'].iloc[-1]:.1f} p/cc")
    print(f"  Kp: {df['kp'].iloc[-1]:.1f}")
    
    # Прогноз
    print("\n[3/3] Прогноз...")
    results = predictor.predict(df)
    
    # Вывод
    print(f"\n{'='*70}")
    print("ИТОГОВЫЙ ПРОГНОЗ")
    print(f"{'='*70}")
    print(f"{'Горизонт':<10} {'Kp':>6} {'Linear':>8} {'LGBM':>8} {'Тихо':>8} {'G1-G2':>8} {'G3+' :>8}")
    print("-" * 80)
    
    for h, r in results.items():
        lgb_str = f"{r['kp_lgbm']:.1f}" if r['kp_lgbm'] is not None else "N/A"
        print(f"  {h:>2} ч      {r['kp']:>5.1f}  {r['kp_linear']:>7.1f}  {lgb_str:>7}  "
              f"{r['p_quiet']:>7.2f}  {r['p_g1_g2']:>7.2f}  {r['p_g3_plus']:>7.2f}")
    
    # Сохранение
    output = {
        "method": "ensemble_linear_lgbm",
        "when": str(df.index[-1]),
        "conditions": {
            "bz_gsm": round(df["bz_gsm"].iloc[-1], 1),
            "by_gse": round(df["by_gse"].iloc[-1], 1),
            "speed": round(df["speed"].iloc[-1], 0),
            "density": round(df["density"].iloc[-1], 1),
            "kp": round(df["kp"].iloc[-1], 1),
        },
        "horizons": results,
    }
    
    output_path = ROOT / "data" / "plots" / "enhanced_forecast_latest.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nСохранено: {output_path}")
    
    # Метрики модели
    print(f"\n{'='*70}")
    print("МЕТРИКИ МОДЕЛИ (тест 2025)")
    print(f"{'='*70}")
    print(f"{'Горизонт':<10} {'MAE':>8} {'±0.5%':>8} {'Метод':<15}")
    print("-" * 80)
    
    metrics = {
        1:  {"mae": 0.278, "acc": 82.6, "method": "Linear"},
        3:  {"mae": 0.643, "acc": 47.6, "method": "Linear"},
        6:  {"mae": 0.765, "acc": 41.3, "method": "LightGBM"},
        10: {"mae": 0.850, "acc": 36.8, "method": "LightGBM"},
        24: {"mae": 0.953, "acc": 34.3, "method": "LightGBM"},
    }
    
    for h, m in metrics.items():
        print(f"  {h:>2} ч      {m['mae']:>7.3f}  {m['acc']:>7.1f}%  {m['method']}")


if __name__ == "__main__":
    import pandas as pd
    main()
