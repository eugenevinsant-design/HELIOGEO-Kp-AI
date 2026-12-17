"""Быстрый гелиофизический прогноз Kp.

Запуск:
    py scripts/forecast_helio.py
    
Или из Python:
    from swxlib.heliophysics_forecast import helio_forecast
    result = helio_forecast()
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from swxlib.heliophysics_forecast import helio_forecast


def main():
    result = helio_forecast()
    
    # Красивый вывод
    print("\n" + "=" * 70)
    print("ГОТОВО")
    print("=" * 70)
    print(f"\nМетод: Гелиофизический (solar wind coupling)")
    print(f"Данные до: {result['when']}")
    print(f"\nТекущие условия:")
    print(f"  Bz: {result['horizons']['1']['drivers']['bz_gsm']} nT")
    print(f"  Vsw: {result['horizons']['1']['drivers']['vsw']} km/s")
    print(f"  Newell: {result['horizons']['1']['drivers']['newell']}")
    
    print(f"\nCarrington rotation: {result['carrington']['rotation_number']}")
    print(f"  Phase: {result['carrington']['phase_degrees']}°")
    
    print(f"\n{'Горизонт':<12} {'Kp':>6} {'Модель':<30}")
    print("-" * 70)
    for h, data in result['horizons'].items():
        print(f"  {h:>2} ч        {data['kp']:>5.1f}  {data['model']}")
    
    # Сохранение
    output_path = ROOT / "data" / "plots" / "helio_forecast_latest.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nСохранено: {output_path}")


if __name__ == "__main__":
    main()
