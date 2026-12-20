"""Observed archive + operational hourly context, without fake imputation.

This is a current snapshot, not historical publication-vintage replay.
Raw frame timestamps label starts of UTC hours. Forecast inference shifts
completed observations to their availability times. GFZ and NOAA estimates
are kept distinct.
"""
from __future__ import annotations

from pathlib import Path
import warnings
import numpy as np
import pandas as pd

from .dataset import load_hourly_frame
from .net import fetch_bytes
from .store import Store

GFZ_URL = 'https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt'
KP_FILL = 9.9  # legacy compatibility only; invalid Kp now removed by parser


def parse_gfz_kp(text: str) -> pd.Series:
    """GFZ daily file: seven initial fields followed by eight 3h Kp values."""
    rows = {}
    for line in text.splitlines():
        p = line.split()
        if not p or p[0].startswith('#') or len(p) < 15:
            continue
        try:
            day = pd.Timestamp(year=int(p[0]), month=int(p[1]), day=int(p[2]))
        except (ValueError, TypeError):
            continue
        for i in range(8):
            try:
                v = float(p[7+i])
            except ValueError:
                continue
            if np.isfinite(v) and 0 <= v <= 9:
                rows[day+pd.Timedelta(hours=3*i)] = round(v*3)/3
    return pd.Series(rows, dtype=float, name='kp').sort_index()


def load_gfz_kp(store=None, *, refresh=True) -> pd.Series:
    store = Store() if store is None else store
    dest = store.gfz_kp()
    if refresh:
        try:
            blob = fetch_bytes(GFZ_URL, timeout=120)
            parsed = parse_gfz_kp(blob.decode('utf-8', errors='replace'))
            if parsed.empty:
                raise ValueError('Empty or invalid GFZ download')
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix('.tmp')
            tmp.write_bytes(blob)
            tmp.replace(dest)
            return parsed
        except (Exception,) as exc:
            warnings.warn(f'GFZ refresh failed ({type(exc).__name__}); checking local cache', RuntimeWarning, stacklevel=2)
    if dest.exists():
        return parse_gfz_kp(dest.read_text(encoding='utf-8', errors='replace'))
    return pd.Series(dtype=float, name='kp')


def expand_gfz_hourly(gfz: pd.Series, idx: pd.DatetimeIndex) -> pd.Series:
    """Repeat only within the exact 3-hour bin, never across missing bins."""
    if gfz.empty:
        return pd.Series(np.nan, index=idx, name='kp')
    gfz = gfz.copy()
    gfz.index = pd.to_datetime(gfz.index, utc=True).tz_localize(None)
    gfz = gfz[~gfz.index.duplicated(keep='last')].sort_index()
    gfz = pd.to_numeric(gfz, errors='coerce').where(lambda s: s.between(0,9))
    return pd.Series(gfz.reindex(idx.floor('3h')).to_numpy(), index=idx, name='kp')


def _read_accum(root, name):
    for suffix in ('.parquet', '.pkl', ''):
        path = root / (name+suffix)
        if not path.exists():
            continue
        try:
            df = pd.read_parquet(path) if suffix == '.parquet' else pd.read_pickle(path)
            if not isinstance(df, pd.DataFrame) or df.empty or not isinstance(df.index, pd.DatetimeIndex):
                continue
            df = df.copy()
            df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)
            return df[~df.index.duplicated(keep='last')].sort_index()
        except Exception as exc:
            warnings.warn(f'Cannot read {name}{suffix}: {type(exc).__name__}', RuntimeWarning, stacklevel=2)
    return pd.DataFrame()


def _live_hourly(data_dir: Path, store=None, *, min_minutes=30, as_of=None):
    """Hourly averages with at least min_minutes distinct valid minute samples."""
    root = Path(data_dir) / 'live' / 'accum'
    out = {}
    for name, mapping in [('rtsw_mag_1m', {'bz_gsm':'bz_gsm','by_gsm':'by_gsm','bt':'bt'}), ('rtsw_wind_1m', {'speed':'proton_speed','density':'proton_density'}), ('kp_est', {'kp_est':'Kp'})]:
        raw = _read_accum(root, name)
        if raw.empty:
            continue
        if as_of is not None:
            raw = raw.loc[raw.index < as_of]
        if raw.empty:
            continue
        for dst, src in mapping.items():
            if src not in raw:
                continue
            s = pd.to_numeric(raw[src], errors='coerce').replace([np.inf,-np.inf],np.nan)
            if dst == 'kp_est':
                out[dst] = s.where(s.between(0,9)).resample('h').last()
                continue
            if dst == 'speed':
                s = s.where((s > 0) & (s < 9999))
            elif dst in ('density','bt'):
                s = s.where((s >= 0) & (s < 999.9))
            else:
                s = s.where(s.abs() < 999.9)
            minute = s.groupby(s.index.floor('min')).last()
            count = minute.resample('h').count()
            mean = minute.resample('h').mean()
            out[dst] = mean.where(count >= min_minutes)
            out[dst+'_samples'] = count
    return pd.DataFrame(out)


def _last(s):
    valid = s.dropna()
    return valid.index[-1].isoformat() if len(valid) else None


def build_live_frame(years=range(2014,2027), *, data_dir='data', gfz=None, refresh=True, as_of=None, min_minutes=30):
    """Current snapshot on a complete hourly grid. No forward-fill of wind."""
    data_dir = Path(data_dir)
    now = pd.Timestamp.now(tz='UTC') if as_of is None else pd.Timestamp(as_of)
    if now.tzinfo is not None:
        now = now.tz_convert('UTC').tz_localize(None)
    now = now.floor('h')
    omni = load_hourly_frame(years, data_dir=data_dir)
    if omni.index.min() > now:
        raise ValueError('No archive history before snapshot time')
    idx = pd.date_range(omni.index.min(), now, freq='h', name='time')
    base = omni.reindex(idx)
    if gfz is None:
        gfz = load_gfz_kp(Store(str(data_dir)), refresh=refresh)
    gfz_hourly = expand_gfz_hourly(gfz, idx)
    live = _live_hourly(data_dir, min_minutes=min_minutes, as_of=now).reindex(idx)
    result = base.copy()
    wind_ok = live.reindex(columns=['speed','density']).notna().all(axis=1)
    mag_ok = live.reindex(columns=['bz_gsm','bt']).notna().all(axis=1)
    for col in ('speed','density'):
        result[col] = base[col].where(~wind_ok, live.reindex(columns=[col])[col])
    # Use one source consistently for all components of the magnetic vector.
    for col in ('bt','bz_gsm','by_gsm','bx_gse','by_gse','bz_gse'):
        result[col] = base[col].where(~mag_ok, live.reindex(columns=[col])[col])
    result['wind_source'] = np.where(wind_ok, 'NOAA_RTSW', np.where(base[['speed','density']].notna().all(axis=1), 'OMNI2', 'missing'))
    result['mag_source'] = np.where(mag_ok, 'NOAA_RTSW', np.where(base[['bz_gsm','bt']].notna().all(axis=1), 'OMNI2', 'missing'))
    result['kp'] = gfz_hourly.combine_first(base['kp'])
    result['kp_source'] = np.where(gfz_hourly.notna(), 'GFZ', np.where(base['kp'].notna(), 'OMNI2', 'missing'))
    # Estimated Kp is diagnostic only until publication vintages are recorded.
    result['kp_est'] = live.reindex(columns=['kp_est'])['kp_est']
    for col in live.columns:
        if col.endswith('_samples'):
            result[col] = live[col]
    meta = {'mode':'live_snapshot', 'archive_revision_aware':False, 'frame_kind':'raw', 'frame_last':now.isoformat(), 'omni_wind_last':_last(base['speed']), 'gfz_kp_last':_last(gfz_hourly), 'kp_last_real':_last(result['kp']), 'kp_est_last':_last(result['kp_est']), 'wind_last':_last(result['speed']), 'bz_last':_last(result['bz_gsm']), 'live_first':None, 'live_last':None, 'min_valid_minutes':min_minutes}
    active = live.reindex(columns=['speed','bz_gsm','kp_est']).notna().any(axis=1)
    if active.any():
        meta['live_first'] = idx[active][0].isoformat()
        meta['live_last'] = idx[active][-1].isoformat()
    return result, meta
