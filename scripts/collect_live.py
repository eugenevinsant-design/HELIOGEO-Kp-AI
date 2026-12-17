r"""Накопление живого потока NOAA SWPC (data/live/accum). Окна 7 суток.

Продукты: rtsw_mag_1m / rtsw_wind_1m (RTSW 1-мин, DSCOVR/ACE/SOLAR-1),
kp_est (estimated Kp, 3-ч). Запись: parquet при pyarrow (не знает pandas-skew),
иначе pickle текущего писателя (писатель==читатель, exe pinned). Чтение tolerant
(parquet -> pickle -> None: битый/2.x-файл не роняет прогон). Индексы всегда
tz-naive (guard в fetch/read/merge — краш "Cannot compare tz-naive and tz-aware"
на merge старых файлов подтверждён боевым прогоном). Сеть: urllib ретраи первым,
curl.exe последним (curl на этой машине 000); одна точка правды: swxlib.net.fetch_bytes.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ACCUM = ROOT / "data" / "live" / "accum"
LOG = ROOT / "data" / "live" / "collect.log"
SWPC = "https://services.swpc.noaa.gov"
USER_AGENT = "swx-live-collector/1.0 (local non-commercial research; polite 1 req/s)"
_MIN_BYTES = 2

PRODUCTS = {
    "rtsw_mag_1m": SWPC + "/json/rtsw/rtsw_mag_1m.json",
    "rtsw_wind_1m": SWPC + "/json/rtsw/rtsw_wind_1m.json",
    "kp_est": SWPC + "/products/noaa-planetary-k-index.json",
}


def _naive_idx(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
        df.index = df.index.tz_convert(None)
    return df


def read_accum_safe(path: Path) -> pd.DataFrame | None:
    """Прочитать накопитель: .parquet -> .pkl -> path (без расширения)."""
    for c in (path.with_suffix(".parquet"), path.with_suffix(".pkl"), path):
        if not c.exists():
            continue
        for reader in (("parquet", lambda p: pd.read_parquet(p, engine="pyarrow")),
                       ("pickle", lambda p: pd.read_pickle(p))):
            try:
                got = reader[1](c)
                return _naive_idx(got) if isinstance(got, pd.DataFrame) else got
            except Exception:
                continue
    return None


def write_accum(df: pd.DataFrame, path: Path) -> None:
    try:
        import pyarrow  # noqa: F401
        _naive_idx(df).to_parquet(path.with_suffix(".parquet"), index=True)
        try:
            path.unlink(missing_ok=True)
        except (TypeError, AttributeError):
            if path.exists():
                path.unlink()
        return
    except ImportError:
        pass
    _naive_idx(df).to_pickle(path)


def local_fetch_bytes(url: str, timeout: int = 120, retries: int = 3) -> bytes:
    last = None
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                blob = r.read()
                if len(blob) < _MIN_BYTES:
                    raise ValueError(f"too small: {len(blob)} bytes")
                return blob
        except (urllib.error.HTTPError, urllib.error.URLError, OSError, ValueError) as e:
            last = e
        time.sleep(1.5 * (attempt + 1))
    try:
        r = subprocess.run(["curl.exe", "-sS", "--max-time", str(timeout), "--retry", "2",
                            "-A", USER_AGENT, url], capture_output=True, timeout=timeout + 15)
        if r.returncode == 0 and len(r.stdout) >= _MIN_BYTES:
            return r.stdout
        last = ValueError(f"curl too small: {len(r.stdout)} bytes") if r.returncode == 0 else last
    except Exception as e:  # noqa: BLE001
        last = e
    raise last or RuntimeError(f"fetch failed: {url}")


def fetch(url: str, timeout: int = 120) -> pd.DataFrame:
    try:
        from swxlib.net import fetch_bytes as net_fetch
        blob = net_fetch(url, timeout=timeout)
    except ImportError:
        blob = local_fetch_bytes(url, timeout=timeout)
    if len(blob) < _MIN_BYTES:
        raise ValueError(f"too small: {len(blob)} bytes")
    df = pd.DataFrame(json.loads(blob.decode("utf-8")))
    if df.empty:
        return df
    t = pd.to_datetime(df["time_tag"], utc=True, format="mixed")
    if isinstance(t, pd.DatetimeIndex):
        t = t.tz_convert(None) if t.tz is not None else t
    else:
        t = t.dt.tz_convert(None) if getattr(t.dt, "tz", None) is not None else t
    df = df.drop(columns=["time_tag"])
    df.index = pd.DatetimeIndex(t)
    return _naive_idx(df[[c for c in df.columns if c == "source" or pd.api.types.is_numeric_dtype(df[c])]])


def run_collect() -> dict:
    ACCUM.mkdir(parents=True, exist_ok=True)
    rec = {"ts": datetime.now(timezone.utc).isoformat(), "ok": {}, "err": {}}
    for name, url in PRODUCTS.items():
        try:
            df = fetch(url)
            if df.empty:
                rec["ok"][name] = {"status": "empty"}
                continue
            # accum/rtsw_mag_1m (без расширения) — ищем .parquet и .pkl
            path = ACCUM / name
            old = read_accum_safe(path)
            n_before = len(old) if old is not None else 0
            combined = _naive_idx(pd.concat([old, df]) if old is not None else df)
            combined = combined[~combined.index.duplicated(keep="last")].sort_index()
            write_accum(combined, path)
            rec["ok"][name] = {"new": len(combined) - n_before, "total": len(combined),
                               "last": str(combined.index[-1])}
            time.sleep(0.3)
        except Exception as e:  # noqa: BLE001
            rec["err"][name] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def main() -> int:
    rec = run_collect()
    for k, v in rec["ok"].items():
        print(k, v)
    for k, v in rec["err"].items():
        print("ERR", k, v, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
