"""Тест улучшенной модели forecast_kp_v2."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
from swxlib.live_context import build_live_frame
from swxlib.forecast_kp_v2 import forecast_kp

def main():
    print("Загрузка живого контекста...")
    df, meta = build_live_frame(range(2014, 2027))
    print(f"  Кадр: {len(df)} строк")
    
    ts = df["kp"].dropna().index[-1]
    print(f"\nПрогноз от: {ts}\n")
    print("=" * 80)
    print(f"{'Горизонт':<10} {'Kp':>6} {'P(тишина)':>10} {'P(буря)':>9} {'G-уровень':<10} {'Модель'}")
    print("=" * 80)
    
    result = forecast_kp(ts, frame=df)
    
    for h, v in result["horizons"].items():
        print(f"  {h:>2} ч    {v['kp']:>5.1f}  {v['p_quiet']:>9.0%}  {v['p_storm']:>8.0%}  "
              f"{str(v['g_level'] or '-'):<10} {v['model']}")
    
    print("=" * 80)
    print(f"\nДрайвер: {result['driver']['strength']} "
          f"(Bz={result['driver']['bz_gsm']}, Vsw={result['driver']['vsw']})")
    
    # Сохранение
    out_path = ROOT / "data" / "plots" / "forecast_v2_output.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\nСохранено: {out_path}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
