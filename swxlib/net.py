"""Минимальный HTTP-helper."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

USER_AGENT = "swx-archive/0.1 (+we are local non-commercial research archive; polite 1 req/s)"


def fetch_bytes(url: str, timeout: int = 60, retries: int = 3) -> bytes:
    last: Exception | None = None
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code in (404, 410, 405):
                raise
            last = e
        except Exception as e:  # noqa: BLE001 — network is messy
            last = e
        time.sleep(1.5 * (attempt + 1))
    raise last or RuntimeError(f"fetch failed: {url}")


def fetch_text(url: str, timeout: int = 60) -> str:
    raw = fetch_bytes(url, timeout=timeout)
    for enc in ("utf-8", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def fetch_json(url: str, timeout: int = 90):
    return json.loads(fetch_text(url, timeout=timeout))


def save_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def download_to(
    url: str,
    path: Path,
    *,
    timeout: int = 90,
    skip_existing: bool = False,
    min_bytes: int = 20,
) -> str:
    """Return status: saved | skipped | missing | error:..."""
    if skip_existing and path.exists() and path.stat().st_size >= min_bytes:
        return "skipped"
    try:
        blob = fetch_bytes(url, timeout=timeout)
    except urllib.error.HTTPError as e:
        if e.code in (404, 410):
            return "missing"
        return f"error:{e.code}"
    except Exception as e:  # noqa: BLE001
        return f"error:{type(e).__name__}"
    if len(blob) < min_bytes:
        return "missing"
    save_atomic(path, blob)
    return "saved"
