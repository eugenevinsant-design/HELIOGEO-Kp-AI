#!/usr/bin/env python3
"""Загружает общедоступные продукты в общую кучу

Примеры
--------
  # последние 60 дней
  python swx_download.py --days 60

  # точный перид
  python swx_download.py --from 2017-09-01 --to 2017-09-30

  # обновление под сервис (последние 4 дня + рефреш послдених суток)
  python swx_download.py --update

  # можно выбирать продукты
  python swx_download.py --from 2024-05-01 --to 2024-05-15 --products daily,donki
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swxlib.download import pull_range, pull_update  # noqa: E402
from swxlib.store import Store  # noqa: E402

PRODUCTS = [
    "daily",
    "forecast",
    "discussion",
    "rsga",
    "annual",
    "omni",
    "omni_min",
    "goes_part",
    "goes_nc",
    "ace",
    "dscovr",
    "solar1",
    "donki",
    "kp",
    "dst",
    "live",
]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from", dest="start", help="Start date YYYY-MM-DD")
    p.add_argument("--to", dest="end", help="End date YYYY-MM-DD (inclusive)")
    p.add_argument("--days", type=int, help="Download the last N days through today (UTC)")
    p.add_argument("--update", action="store_true", help="Update mode: rewrite last 4 days")
    p.add_argument("--lookback", type=int, default=4, help="Days rewritten in --update (default 4)")
    p.add_argument("--products", default=",".join(PRODUCTS), help=f"Comma list from: {', '.join(PRODUCTS)}")
    p.add_argument("--data-dir", default=None, help="Warehouse root (default: ./data or env $SWX_DATA)")
    p.add_argument("--force", action="store_true", help="Re-download files that already exist")
    p.add_argument("-q", "--quiet", action="store_true")
    args = p.parse_args(argv)

    store = Store(args.data_dir)
    products = [x.strip() for x in args.products.split(",") if x.strip()]
    today = datetime.now(timezone.utc).date()

    if args.update:
        stats = pull_update(store, lookback_days=args.lookback, verbose=not args.quiet)
    else:
        if args.days:
            end = today
            start = today - timedelta(days=args.days)
        elif args.start:
            start = date.fromisoformat(args.start)
            end = date.fromisoformat(args.end) if args.end else today
        else:
            p.error("specify --from/--to, --days, or --update")
            return 2
        stats = pull_range(
            store,
            start,
            end,
            products=products,
            skip_existing=not args.force,
            verbose=not args.quiet,
        )

    print(f"data dir: {store.root}")
    print("stats:", stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
