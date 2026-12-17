#!/usr/bin/env python3
"""Выстреливает JSON-срез из набора данных

Examples
--------
  python swx_query.py 2017-09-06T12:00:00Z
  python swx_query.py 2024-05-10 --window 24h
  python swx_query.py now
  python swx_query.py 2017-09-06 -o /tmp/20170906.json

  python swx_query.py --serve --port 8080
  curl http://127.0.0.1:8080/now
  curl http://127.0.0.1:8080/2017-09-06T12:00:00Z?window=24h
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swxlib.httpapi import serve  # noqa: E402
from swxlib.query import query  # noqa: E402

DEFAULT_PORT = 8080


def _run(when: str, args) -> dict:
    use_live = None
    if getattr(args, "live", False):
        use_live = True
    if getattr(args, "no_live", False):
        use_live = False
    return query(when, data_dir=args.data_dir, window=args.window, use_live=use_live)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("when", nargs="?", help="UTC datetime, date, or 'now' (omit with --serve)")
    p.add_argument("--window", default="ut_day", help="ut_day | 1h | 6h | 24h | 3d")
    p.add_argument("--data-dir", default=None, help="Warehouse root (default: ./data or envir $SWX_DATA)")
    p.add_argument("--live", action="store_true", help="Force use of data/live snapshots")
    p.add_argument("--no-live", action="store_true", help="Never use live snapshots")
    p.add_argument("-o", "--output", help="Write JSON to this path instead of stdout")
    p.add_argument("--pretty", action="store_true", help="Indent JSON (default forTTY)")
    p.add_argument("--serve", action="store_true", help="Server mode")
    p.add_argument("--host", default="0.0.0.0", help="Bind address for --serve")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Port for --serve (default {DEFAULT_PORT})")
    args = p.parse_args(argv)

    if args.serve:
        def builder(when: str, params: dict):
            window = (params.get("window") or [args.window])[0]
            use_live = None
            if params.get("live", [""])[0].lower() in {"1", "true", "yes"}:
                use_live = True
            if params.get("no_live", [""])[0].lower() in {"1", "true", "yes"}:
                use_live = False
            doc = query(when, data_dir=args.data_dir, window=window, use_live=use_live)
            return 200, doc

        serve(args.host, args.port, builder, "swx_query")
        return 0

    if not args.when:
        p.error("when is required unless --serve")
        return 2

    doc = _run(args.when, args)
    pretty = args.pretty or (not args.output and sys.stdout.isatty())
    blob = json.dumps(doc, indent=2 if pretty else None, default=str)
    if args.output:
        Path(args.output).write_text(blob + "\n", encoding="utf-8")
        print(args.output)
    else:
        print(blob)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
