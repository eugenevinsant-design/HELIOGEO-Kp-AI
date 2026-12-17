"""Добивка пробелов в архиве DONKI CMEAnalysis.

Читает покрытые интервалы из имён файлов data/donki/cmeapi_A_B.json,
находит непокрытые даты в [START, END] и докачивает их 59-дневными окнами
через api.nasa.gov (DEMO_KEY, ~30 запр/ч, пауза 130 с).

Запуск: py -3.13 scripts/dl_donki_gaps.py
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from datetime import date
from pathlib import Path

OUT = Path("data/donki")
URL = ("https://api.nasa.gov/DONKI/CMEAnalysis?startDate={a}&endDate={b}"
       "&mostAccurateOnly=true&api_key=DEMO_KEY")
PAUSE = 130
START = date(2014, 1, 1)
END = date(2026, 11, 24)


def covered() -> list[tuple[int, int]]:
    ivs = []
    for f in OUT.glob("cmeapi_*.json"):
        m = re.match(r"cmeapi_(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})\.json", f.name)
        if m and f.stat().st_size >= 2:
            ivs.append((date.fromisoformat(m.group(1)).toordinal(),
                        date.fromisoformat(m.group(2)).toordinal()))
    ivs.sort()
    return ivs


def gaps() -> list[tuple[date, date]]:
    ivs = covered()
    out = []
    cur = START.toordinal()
    end = END.toordinal()
    for a, b in ivs:
        if a > cur:
            out.append((cur, min(a - 1, end)))
        cur = max(cur, b + 1)
        if cur > end:
            break
    if cur <= end:
        out.append((cur, end))
    # разбить на 59-дневные куски
    res = []
    for a, b in out:
        while a <= b:
            c = min(a + 58, b)
            res.append((date.fromordinal(a), date.fromordinal(c)))
            a = c + 1
    return res


def main() -> None:
    todo = [(a, b) for a, b in gaps()
            if not (OUT / f"cmeapi_{a.isoformat()}_{b.isoformat()}.json").exists()]
    print(f"пробелов к загрузке: {len(todo)}", flush=True)
    for i, (a, b) in enumerate(todo):
        f = OUT / f"cmeapi_{a.isoformat()}_{b.isoformat()}.json"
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
                    print("  429, пауза 15 мин", flush=True)
                    time.sleep(900)
                else:
                    print(f"  HTTP {e.code} {a}..{b}, пропуск", flush=True)
                    break
            except Exception as e:
                print(f"  {type(e).__name__} {a}..{b}, повтор {attempt + 1}", flush=True)
                time.sleep(60)
        time.sleep(PAUSE)
    print("готово", flush=True)


if __name__ == "__main__":
    main()
