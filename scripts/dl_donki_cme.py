"""Докачка DONKI CMEAnalysis 2014-2026 через api.nasa.gov (DEMO_KEY).

Прямой хост kauai.ccmc.gsfc.nasa.gov недоступен из сети; зеркало
api.nasa.gov работает, но DEMO_KEY ограничен ~30 запр/ч, поэтому качаем
2-месячными окнами с паузой 130 с (~2.8 ч на весь архив).
Файлы: data/donki/cmeapi_YYYY-MM_YYYY-MM.json (совместимо с
swxlib/cme_features.py — глоб cmeapi_* добавлен в загрузчик).

Запуск: py -3.13 scripts/dl_donki_cme.py
"""
from __future__ import annotations

import json
import time
import urllib.request
from datetime import date
from pathlib import Path

OUT = Path("data/donki")
URL = ("https://api.nasa.gov/DONKI/CMEAnalysis?startDate={a}&endDate={b}"
       "&mostAccurateOnly=true&api_key=DEMO_KEY")
PAUSE = 130
RETRY_PAUSE = 900


def windows(start: date, end: date):
    # окна по 59 дней (лимит API ~60 дней на запрос)
    a = start.toordinal()
    e = end.toordinal()
    while a <= e:
        b = min(a + 58, e)
        yield date.fromordinal(a), date.fromordinal(b)
        a = b + 1


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    import os
    start = date.fromisoformat(os.environ.get("CME_DL_START", "2014-01-01"))
    todo = []
    for a, b in windows(start, date(2026, 11, 24)):
        f = OUT / f"cmeapi_{a.isoformat()}_{b.isoformat()}.json"
        if not f.exists() or f.stat().st_size < 2:
            todo.append((a, b, f))
    print(f"окон всего, к загрузке: {len(todo)}", flush=True)
    for i, (a, b, f) in enumerate(todo):
        url = URL.format(a=a.isoformat(), b=b.isoformat())
        for attempt in range(4):
            try:
                r = urllib.request.urlopen(
                    urllib.request.Request(url, headers={"User-Agent": "swx/1.0"}), timeout=90)
                recs = json.load(r)
                f.write_text(json.dumps(recs), encoding="utf-8")
                print(f"[{i + 1}/{len(todo)}] {a}..{b}: {len(recs)} записей", flush=True)
                break
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    print(f"  429, пауза {RETRY_PAUSE // 60} мин (попытка {attempt + 1})", flush=True)
                    time.sleep(RETRY_PAUSE)
                else:
                    print(f"  HTTP {e.code} {a}..{b}, пропуск", flush=True)
                    break
            except Exception as e:
                print(f"  {type(e).__name__} {a}..{b}, повтор {attempt + 1}", flush=True)
                time.sleep(60)
        else:
            print(f"  НЕ СКАЧАЛОСЬ: {a}..{b}", flush=True)
        time.sleep(PAUSE)
    print("готово", flush=True)


if __name__ == "__main__":
    main()
