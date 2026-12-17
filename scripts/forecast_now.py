"""Unified live or archive forecast, with explicit model availability."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from swxlib.dataset import load_hourly_frame
from swxlib.forecast_kp import forecast_kp, CONTEXT


def g3_proba_at(df, ts):
    """Fail closed until the legacy detector is retrained and revalidated."""
    return {'proba': None, 'alert': None, 'threshold': None, 'status': 'awaiting_retraining_and_validation', 'model': None, 'reason': 'Legacy 48h detector not validated on the revised causal data contract'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--when', default=None)
    ap.add_argument('--archive', action='store_true')
    ap.add_argument('--no-refresh', action='store_true')
    ap.add_argument('--data-dir', default=str(ROOT/'data'))
    ap.add_argument('--point-mode', choices=['median','hybrid'], default='median')
    ap.add_argument('--json', default=None)
    args = ap.parse_args()
    if args.archive:
        df = load_hourly_frame(range(2014,2027), data_dir=args.data_dir)
        ts = pd.Timestamp(args.when) if args.when else df['kp'].dropna().index[-1]
        meta = {'mode':'archive', 'archive_revision_aware':False}
    else:
        from swxlib.live_context import build_live_frame
        now = pd.Timestamp.now(tz='UTC').tz_localize(None).floor('h')
        if args.when:
            requested = pd.Timestamp(args.when)
            if requested.tzinfo is not None:
                requested = requested.tz_convert('UTC').tz_localize(None)
            if requested != now:
                ap.error('Use --archive for historical issue times; live snapshots are not historical vintages')
        ts = now
        df, meta = build_live_frame(data_dir=args.data_dir, refresh=not args.no_refresh, as_of=now)
    fc = forecast_kp(ts, frame=df, frame_kind='raw', point_mode=args.point_mode)
    out = {'when':fc['when'], 'kp_forecast':[{'h':int(h), **values} for h,values in fc['horizons'].items()], 'g3_48h':g3_proba_at(df,ts), 'driver':fc['driver'], 'quality':fc['quality'], 'model':fc['model'], 'context':meta}
    text = json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False)
    if args.json:
        dest = Path(args.json)
        dest.write_text(text, encoding='utf-8')
        print(f'Saved: {dest}')
    else:
        print(text)


if __name__ == '__main__':
    main()
