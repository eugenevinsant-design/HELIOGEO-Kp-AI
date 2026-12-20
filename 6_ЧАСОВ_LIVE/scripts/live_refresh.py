"""LIVE — «Прогноз на 6 часов»: refresh operational live state.

Fetches the independently published feeds used by the live contract:
  * NOAA SWPC RTSW 1-minute solar wind and IMF (active primary spacecraft);
  * NOAA SWPC planetary K-index (7-day preliminary, diagnostic);
  * NOAA SWPC Kyoto Dst hourly (7-day);
  * GFZ daily Kp/SN/F10.7 file (authoritative Kp/daily source);
  * NOAA 10cm flux summary (diagnostic only).

State is accumulated atomically under ``state/live/`` inside this package.
Network failures are recorded in ``state/live/last_refresh.json`` and cached
state is never deleted.  This script never touches frozen FINISH packages.

Example:
    python scripts\\live_refresh.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from swxlib.live6h import refresh_live_state  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', type=Path, default=PACKAGE_ROOT / 'data')
    ap.add_argument('--state-dir', type=Path, default=PACKAGE_ROOT / 'state')
    ap.add_argument('--timeout', type=int, default=60)
    ap.add_argument('--allow-partial', action='store_true',
                    help='Return success even if a feed failed (errors are still recorded)')
    args = ap.parse_args()
    data_dir = args.data_dir if args.data_dir.is_absolute() else PACKAGE_ROOT / args.data_dir
    state_dir = args.state_dir if args.state_dir.is_absolute() else PACKAGE_ROOT / args.state_dir
    report = refresh_live_state(data_dir, state_dir, timeout=args.timeout)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    critical = ('rtsw_mag', 'rtsw_wind', 'gfz', 'kyoto_dst')
    failed = [k for k in critical if k in report.get('errors', {})]
    if failed and not args.allow_partial:
        print(f'CRITICAL FEED FAILURE: {failed}', file=sys.stderr)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
