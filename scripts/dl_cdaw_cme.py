"""Скачивание каталога CDAW LASCO CME (univYYYY_MM.html) 2014-2026.

Запасной источник к DONKI: cdaw.gsfc.nasa.gov доступен без ключа и лимитов.
Файлы: data/cdaw/univYYYY_MM.html. Парсинг — в swxlib/cme_features.py.

Запуск: py -3.13 scripts/dl_cdaw_cme.py
"""
from __future__ import annotations

import time
import urllib.request
from datetime import date
from pathlib import Path

OUT = Path("data/cdaw")
BASE = "https://cdaw.gsfc.nasa.gov/CME_list/UNIVERSAL/{ym}/univ{ym}.html"


def months(start: date, end: date):
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield y, m
        m += 1
        if m > 12:
            y, m = y + 1, 1


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    todo = []
    for y, m in months(date(2014, 1, 1), date(2026, 11, 24)):
        f = OUT / f"univ{y}_{m:02d}.html"
        if not f.exists() or f.stat().st_size < 1000:
            todo.append((y, m, f))
    print(f"месяцев к загрузке: {len(todo)}", flush=True)
    for i, (y, m, f) in enumerate(todo):
        url = BASE.format(ym=f"{y}_{m:02d}")
        for attempt in range(3):
            try:
                r = urllib.request.urlopen(
                    urllib.request.Request(url, headers={"User-Agent": "swx/1.0"}), timeout=60)
                f.write_bytes(r.read())
                print(f"[{i + 1}/{len(todo)}] {y}-{m:02d}: {f.stat().st_size // 1024} КБ", flush=True)
                break
            except Exception as e:
                print(f"  {type(e).__name__} {y}-{m:02d} (попытка {attempt + 1})", flush=True)
                time.sleep(20)
        time.sleep(0.5)
    print("готово", flush=True)


if __name__ == "__main__":
    main()
