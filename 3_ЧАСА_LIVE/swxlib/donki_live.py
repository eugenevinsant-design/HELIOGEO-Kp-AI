"""DONKI CMEAnalysis — earth-directed CME detection.

NASA Space Weather Data Integrated Kernel (DONKI) API:
  https://api.nasa.gov/DONKI/

Используется для обнаружения CME, направленных на Землю,
за 24-48 часов до удара по магнитосфере.

Запуск:
    from swxlib.donki_live import cme_features_at, refresh_donki_cache
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# --- Конфигурация ---
DONKI_API_KEY = "DEMO_KEY"  # NASA предоставляет DEMO_KEY для базового доступа
DONKI_BASE_URL = "https://api.nasa.gov/DONKI"

# Кэш локальный
DONKI_CACHE_DIR = Path("data/donki_cache")
DONKI_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# CME параметры
CME_SPEED_THRESHOLD = 500  # km/s — порог для "быстрых" CME
CME_EARTH_DIRECTED = "Earth-directed"  # тип CME


def _get_api_key() -> str:
    """Загрузка API ключа из файла или использование DEMO_KEY."""
    key_path = Path(".donki_key")
    if key_path.exists():
        return key_path.read_text().strip()
    return DONKI_API_KEY


def _donki_url(endpoint: str, params: Optional[dict] = None) -> str:
    """Формирование URL для DONKI API."""
    key = _get_api_key()
    base = f"{DONKI_BASE_URL}/{endpoint}"
    if params is None:
        params = {}
    params["api_key"] = key
    query = "&".join(f"{k}={v}" for k, v in params.items())
    return f"{base}?{query}"


def _fetch_donki_json(url: str, cache_key: str, max_age_hours: int = 1) -> Optional[dict]:
    """Загрузка JSON с кэшированием."""
    cache_file = DONKI_CACHE_DIR / f"{cache_key}.json"
    
    # Проверяем кэш
    if cache_file.exists():
        age = time.time() - cache_file.stat().st_mtime
        if age < max_age_hours * 3600:
            try:
                return json.loads(cache_file.read_text())
            except Exception:
                pass
    
    # Загрузка с retry
    import urllib.request
    import urllib.error
    
    for attempt in range(3):
        try:
            req = urllib.request.Request(url)
            req.add_header("User-Agent", "KpForecast/1.0")
            
            with urllib.request.urlopen(req, timeout=30) as response:
                data = json.loads(response.read().decode("utf-8"))
                
                # Сохраняем в кэш
                tmp_file = cache_file.with_suffix(".tmp")
                tmp_file.write_text(json.dumps(data, default=str))
                tmp_file.rename(cache_file)
                
                return data
        except urllib.error.URLError as e:
            print(f"  [DONKI] Error (attempt {attempt+1}/3): {e}")
            if attempt < 2:
                time.sleep(2 ** attempt)
            else:
                return None
        except Exception as e:
            print(f"  [DONKI] Unexpected error: {e}")
            return None
    
    return None


def fetch_cme_analysis(start_date: str, end_date: str) -> list[dict]:
    """
    Загрузка CME Analysis данных из DONKI.
    
    Args:
        start_date: "YYYY-MM-DD"
        end_date: "YYYY-MM-DD"
    
    Returns:
        Список CME событий с параметрами
    """
    url = _donki_url("CME", {
        "startDateTime": start_date,
        "endDateTime": end_date,
    })
    
    data = _fetch_donki_json(url, f"cme_{start_date}_{end_date}", max_age_hours=6)
    
    if not data or not isinstance(data, list):
        return []
    
    results = []
    for cme in data:
        # Извлечение ключевых параметров
        speed = None
        if "speed" in cme:
            try:
                speed = float(cme["speed"])
            except (ValueError, TypeError):
                pass
        
        direction = cme.get("direction", "")
        is_earth_directed = CME_EARTH_DIRECTED in direction if direction else False
        
        results.append({
            "id": cme.get("name", ""),
            "start_datetime": cme.get("startDateTime", ""),
            "speed": speed,
            "direction": direction,
            "is_earth_directed": is_earth_directed,
            "width": cme.get("width"),
            "source": cme.get("sourceRegion", ""),
        })
    
    return results


def fetch_cme_analysis_hourly(hour: pd.Timestamp) -> list[dict]:
    """Загрузка CME за последние 48 часов."""
    end = hour.strftime("%Y-%m-%d")
    start = (hour - timedelta(hours=48)).strftime("%Y-%m-%d")
    
    return fetch_cme_analysis(start, end)


def cme_features_at(time_range: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Вычисление CME-признаков для временного ряда.
    
    Args:
        time_range: DatetimeIndex для анализа
    
    Returns:
        DataFrame с CME-признаками по часам
    """
    if len(time_range) == 0:
        return pd.DataFrame(columns=["cme_n72", "cme_vmax72", "cme_in48"])
    
    # Загрузка CME за последние 72 часа
    start = time_range[0] - timedelta(hours=72)
    end = time_range[-1]
    
    cmes = fetch_cme_analysis(
        start.strftime("%Y-%m-%d"),
        end.strftime("%Y-%m-%d")
    )
    
    if not cmes:
        return pd.DataFrame({
            "cme_n72": [0] * len(time_range),
            "cme_vmax72": [0] * len(time_range),
            "cme_in48": [0] * len(time_range),
        }, index=time_range)
    
    # Парсим datetime
    cme_times = []
    for cme in cmes:
        try:
            t = pd.Timestamp(cme["start_datetime"])
            cme_times.append((t, cme))
        except Exception:
            continue
    
    if not cme_times:
        return pd.DataFrame({
            "cme_n72": [0] * len(time_range),
            "cme_vmax72": [0] * len(time_range),
            "cme_in48": [0] * len(time_range),
        }, index=time_range)
    
    # Вычисляем признаки
    features = []
    for t in time_range:
        # CME за последние 72 часа
        recent_72 = [
            cme for dt, cme in cme_times
            if (t - pd.Timedelta(hours=72)) <= dt <= t
        ]
        
        # CME за последние 48 часов, направленные на Землю
        recent_48_earth = [
            cme for dt, cme in cme_times
            if (t - pd.Timedelta(hours=48)) <= dt <= t
            and cme.get("is_earth_directed", False)
        ]
        
        n_72 = len(recent_72)
        vmax_72 = max((c.get("speed") or 0 for c in recent_72), default=0)
        in_48 = 1.0 if recent_48_earth else 0.0
        
        # Нормализация скорости
        if vmax_72 > 1000:
            vmax_norm = 3.0
        elif vmax_72 > 700:
            vmax_norm = 2.0
        elif vmax_72 > 500:
            vmax_norm = 1.0
        else:
            vmax_norm = 0.0
        
        features.append({
            "cme_n72": n_72,
            "cme_vmax72": vmax_norm,
            "cme_in48": in_48,
        })
    
    return pd.DataFrame(features, index=time_range)


def refresh_donki_cache(hours: int = 24):
    """
    Обновление кэша DONKI за последние N часов.
    
    Вызывать периодически (например, раз в 6 часов) для поддержания
    актуальности CME-данных.
    """
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    start = now - timedelta(hours=hours)
    
    print(f"[DONKI] Обновление кэша: {start.date()} to {now.date()}")
    
    # Разбиваем на дни для API
    current = start.date()
    end = now.date()
    
    while current <= end:
        next_day = current + timedelta(days=1)
        if next_day > end:
            next_day = end
        
        try:
            cmes = fetch_cme_analysis(
                current.strftime("%Y-%m-%d"),
                next_day.strftime("%Y-%m-%d")
            )
            print(f"  {current}: {len(cmes)} CME events")
        except Exception as e:
            print(f"  {current}: Error - {e}")
        
        current = next_day
    
    print("[DONKI] Кэш обновлён")


# --- Быстрая проверка ---
if __name__ == "__main__":
    # Тестовый прогон
    print("Testing DONKI CMEAnalysis...")
    
    # Последние 48 часов
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    time_range = pd.date_range(now - timedelta(hours=48), now, freq="1h")
    
    features = cme_features_at(time_range)
    print(f"\nCME Features (last 48h):")
    print(features.tail())
    
    # Обновление кэша
    refresh_donki_cache(24)
