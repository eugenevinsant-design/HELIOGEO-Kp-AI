#!/usr/bin/env python3
"""Return the SWPC Forecast Discussion (or RSGA fallback) for a UTC datetime.

Forecast Discussion is issued at 0030 and 1230 UTC from 2024-03-01.
Before that — and as a second voice after that — the daily RSGA (~2200 UTC)
is used.

Examples
--------
  python swx_discussion.py now
  python swx_discussion.py 2026-09-21T18:00:00Z --pretty
  python swx_discussion.py 2017-09-06T23:30:00Z          # RSGA
  python swx_discussion.py 2026-09-22 --list
  python swx_discussion.py now --prefer rsga -o disc.json

  python swx_discussion.py --serve --port 8081
  curl http://127.0.0.1:8081/now
  curl 'http://127.0.0.1:8081/2017-09-06T23:30:00Z?prefer=rsga'
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swxlib.discussion import query_discussion  # noqa: E402
from swxlib.httpapi import serve  # noqa: E402

DEFAULT_PORT = 8081


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("when", nargs="?", help="UTC datetime, date, or 'now' (omit with --serve)")
    p.add_argument("--prefer", choices=("discussion", "rsga"), help="Force one product family")
    p.add_argument("--list", action="store_true", help="Only list issuances at or before this time")
    p.add_argument("--data-dir", default=None, help="Warehouse root (default: ./data or $SWX_DATA)")
    p.add_argument("-o", "--output", help="Write JSON to this path")
    p.add_argument("--pretty", action="store_true")
    p.add_argument("--no-text", action="store_true", help="Drop the raw text field (keep sections only)")
    p.add_argument("--serve", action="store_true", help="Serve GET /DATETIME on HTTP")
    p.add_argument("--host", default="0.0.0.0", help="Bind address for --serve")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Port for --serve (default {DEFAULT_PORT})")
    args = p.parse_args(argv)

    if args.serve:
        def builder(when: str, params: dict):
            prefer = (params.get("prefer") or [args.prefer])[0] or None
            if prefer not in {"discussion", "rsga", None}:
                raise ValueError("prefer must be discussion or rsga")
            list_only = args.list or (params.get("list") or ["0"])[0].lower() in {"1", "true", "yes"}
            no_text = args.no_text or (params.get("no_text") or ["0"])[0].lower() in {"1", "true", "yes"}
            doc = query_discussion(
                when,
                data_dir=args.data_dir,
                prefer=prefer,
                list_only=list_only,
            )
            if no_text:
                doc.pop("text", None)
            return 200, doc

        serve(args.host, args.port, builder, "swx_discussion")
        return 0

    if not args.when:
        p.error("when is required unless --serve")
        return 2

    doc = query_discussion(
        args.when,
        data_dir=args.data_dir,
        prefer=args.prefer,
        list_only=args.list,
    )
    if args.no_text:
        doc.pop("text", None)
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
