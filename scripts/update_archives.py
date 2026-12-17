"""Еженедельная докачка архивных источников.

  - OMNI2 hourly за текущий и прошлый год (SPDF, перезапись)
  - CDAW LASCO CME: недостающие месяцы (scripts/dl_cdaw_cme.py)

GFZ Kp не качается здесь: он подтягивается свежим при каждом прогнозе
(swxlib/live_context.py). Возвращает dict для артефакта автоматизации.
"""
from __future__ import annotations

import ssl
import time
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OMNI_URL = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{year}.dat"


def _ctx():
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def run_update() -> dict:
    rec = {"ts": str(date.today()), "ok": {}, "err": {}}
    year = date.today().year
    omni_dir = ROOT / "data" / "omni"
    omni_dir.mkdir(parents=True, exist_ok=True)
    for y in (year - 1, year):
        dest = omni_dir / f"omni2_{y}.dat"
        try:
            tmp = dest.with_suffix(".tmp")
            urllib.request.urlretrieve(OMNI_URL.format(year=y), str(tmp))
            tmp.replace(dest)
            rec["ok"][f"omni_{y}"] = {"bytes": dest.stat().st_size}
            time.sleep(0.5)
        except Exception as e:  # noqa: BLE001
            rec["err"][f"omni_{y}"] = f"{type(e).__name__}: {e}"

    try:
        before = len(list((ROOT / "data" / "cdaw").glob("univ*.html")))
        import os
        os.chdir(ROOT)
        try:
            from scripts.dl_cdaw_cme import main as dl_cdaw
        except ModuleNotFoundError:
            from dl_cdaw_cme import main as dl_cdaw  # запуск как скрипт из scripts/
        dl_cdaw()
        after = len(list((ROOT / "data" / "cdaw").glob("univ*.html")))
        rec["ok"]["cdaw"] = {"months_before": before, "months_after": after}
    except Exception as e:  # noqa: BLE001
        rec["err"]["cdaw"] = f"{type(e).__name__}: {e}"
    return rec


if __name__ == "__main__":
    import json
    print(json.dumps(run_update(), ensure_ascii=False, indent=2))
