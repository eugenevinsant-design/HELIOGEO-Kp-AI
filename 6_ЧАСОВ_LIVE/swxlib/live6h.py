"""Operational live-compatible data contracts for the 6-hour-horizon Kp model.

The frozen FINISH 3h package reads OMNI2 columns directly.  For live
operation the same physical quantities come from different, independently
published feeds with their own timestamps and latencies.  This module makes
that contract explicit:

* archive training uses OMNI2 hourly solar wind / IMF / Dst, but Kp, sunspot
  number and F10.7 are taken from the GFZ daily file -- the same source that
  is available in live operation;
* the runtime frame overlays completed NOAA RTSW hourly averages, GFZ Kp and
  daily solar indices, and Kyoto/NOAA Dst on top of the archive tail;
* every transformation is causal: observations at issue time t are only
  available through t - 1 h (observation_lag_hours=1), and Kp bins only
  after closure plus the configured publication delay.

Nothing here writes to the frozen FINISH packages or to the repository's
legacy live utilities.  All mutable live state lives under the package's
``state/`` directory.
"""
from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import time
import urllib.request

import numpy as np
import pandas as pd

from .dataset import hourly_grid, load_hourly_frame
from .distributional_lgbm import make_features
from .tiered_6h import SCHEMA as TIERED_SCHEMA, data_config, prepare_data as _base_prepare_data
from .probability import apply_temperature, normalize_mass

LIVE_SCHEMA = TIERED_SCHEMA
GFZ_FILENAME = 'Kp_ap_Ap_SN_F107_since_1932.txt'
RAW_COLUMNS = (
    'speed', 'density', 'bt', 'by_gsm', 'bz_gsm', 'dst', 'kp',
    'sunspot_number_raw', 'solar_flux_f107_raw',
)
LIVE_FEEDS = {
    'rtsw_mag': 'https://services.swpc.noaa.gov/json/rtsw/rtsw_mag_1m.json',
    'rtsw_wind': 'https://services.swpc.noaa.gov/json/rtsw/rtsw_wind_1m.json',
    'propagated_solar_wind': 'https://services.swpc.noaa.gov/products/geospace/propagated-solar-wind.json',
    'kp_est': 'https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json',
    'kyoto_dst': 'https://services.swpc.noaa.gov/products/kyoto-dst.json',
    'gfz': 'https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt',
    'f107_10cm': 'https://services.swpc.noaa.gov/products/summary/10cm-flux.json',
}
USER_AGENT = 'swx-live6h/1.0 (local non-commercial research; polite)'


# ---------------------------------------------------------------------------
# GFZ daily source (Kp, SN, F10.7)
# ---------------------------------------------------------------------------
def parse_gfz_text(text: str) -> dict:
    """Parse GFZ Kp/SN/F10.7 daily file into causal 3-hour and daily series.

    Returns ``{'kp': Series at 3h bin starts, 'daily': DataFrame[sn, f107]}``.
    Kp is snapped to the 1/3 grid; invalid/fill values are dropped.
    """
    kp_rows: dict[pd.Timestamp, float] = {}
    daily_rows: list[tuple[pd.Timestamp, float, float]] = []
    for line in text.splitlines():
        parts = line.split()
        if not parts or parts[0].startswith('#') or len(parts) < 28:
            continue
        try:
            day = pd.Timestamp(year=int(parts[0]), month=int(parts[1]), day=int(parts[2]))
        except (ValueError, TypeError):
            continue
        for i in range(8):
            try:
                v = float(parts[7 + i])
            except (ValueError, TypeError):
                continue
            if math.isfinite(v) and 0.0 <= v <= 9.0:
                kp_rows[day + pd.Timedelta(hours=3 * i)] = round(v * 3.0) / 3.0
        try:
            sn = float(parts[-4])
            f107 = float(parts[-3])  # observed F10.7, not adjusted
        except (ValueError, TypeError):
            continue
        if not (math.isfinite(sn) and math.isfinite(f107)) or sn < 0 or f107 <= 0:
            continue
        daily_rows.append((day, sn, f107))
    kp = pd.Series(kp_rows, dtype=float, name='kp').sort_index()
    if daily_rows:
        daily = pd.DataFrame(daily_rows, columns=['time', 'sn', 'f107']).set_index('time').sort_index()
        daily = daily[~daily.index.duplicated(keep='last')]
    else:
        daily = pd.DataFrame(columns=['sn', 'f107'], dtype=float)
    return {'kp': kp, 'daily': daily}


def gfz_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / 'gfz' / GFZ_FILENAME


def load_gfz_snapshot(data_dir: str | Path, state_dir: str | Path | None = None) -> tuple[dict, str]:
    """Prefer a refreshed state snapshot, else the immutable package snapshot."""
    candidates = []
    if state_dir is not None:
        candidates.append(Path(state_dir) / 'live' / 'gfz_latest.txt')
    candidates.append(gfz_path(data_dir))
    for path in candidates:
        if path.exists():
            parsed = parse_gfz_text(path.read_text(encoding='utf-8', errors='replace'))
            if not parsed['kp'].empty:
                return parsed, str(path)
    raise FileNotFoundError('No GFZ Kp/SN/F10.7 file available')


def expand_gfz_kp(kp: pd.Series, idx: pd.DatetimeIndex) -> pd.Series:
    """Repeat a GFZ Kp value only inside its exact 3-hour bin."""
    if kp.empty:
        return pd.Series(np.nan, index=idx, name='kp')
    s = pd.to_numeric(kp, errors='coerce').copy()
    s.index = pd.to_datetime(s.index).tz_localize(None) if getattr(s.index, 'tz', None) is not None else pd.to_datetime(s.index)
    s = s[~s.index.duplicated(keep='last')].sort_index().where(lambda x: x.between(0.0, 9.0))
    return pd.Series(s.reindex(idx.floor('3h')).to_numpy(dtype=float), index=idx, name='kp')


def expand_daily_delayed_source(daily: pd.Series, idx: pd.DatetimeIndex) -> pd.Series:
    """Broadcast a daily GFZ value to all hours of its own UTC day."""
    if daily.empty:
        return pd.Series(np.nan, index=idx)
    s = pd.to_numeric(daily, errors='coerce').copy()
    s.index = pd.to_datetime(s.index).normalize()
    s = s[~s.index.duplicated(keep='last')].sort_index()
    return pd.Series(s.reindex(idx.normalize()).to_numpy(dtype=float), index=idx)


def load_live_compatible_archive(data_dir: str | Path, years) -> pd.DataFrame:
    """Load causal hourly raw frame with live-equivalent index sources.

    OMNI2 supplies solar wind, IMF and Dst.  Kp truth/feature, sunspot number
    and F10.7 come from the packaged GFZ daily file, exactly the feed used in
    operation; OMNI's own Kp/SN/F10.7 are ignored.
    """
    data_dir = Path(data_dir)
    raw = load_hourly_frame(sorted(set(int(y) for y in years)), data_dir=data_dir, strict=False)
    if raw.empty:
        raise ValueError('Empty OMNI2 archive')
    gfz, _ = load_gfz_snapshot(data_dir)
    idx = raw.index
    gfz_kp = expand_gfz_kp(gfz['kp'], idx)
    if gfz_kp.notna().mean() < 0.5:
        raise ValueError('GFZ Kp does not cover the requested archive interval')
    sn = expand_daily_delayed_source(gfz['daily']['sn'], idx)
    f107 = expand_daily_delayed_source(gfz['daily']['f107'], idx)
    out = raw.copy()
    out['kp'] = gfz_kp
    out['sunspot_number_raw'] = sn
    out['solar_flux_f107_raw'] = f107
    for col in RAW_COLUMNS:
        if col not in out:
            out[col] = np.nan
    out = out.reindex(columns=list(RAW_COLUMNS)).astype(float)
    out = hourly_grid(out)
    return out


def prepare_live_data(config, raw=None):
    """Build aligned train/val/test parts from live-compatible raw data.

    Same feature engineering, train-only scaling and purged chronological
    splits as the historical model; only the raw data contract changed.
    """
    if raw is None:
        years = list(config.years_train) + list(config.years_val) + list(config.years_test)
        raw = load_live_compatible_archive(config.data_dir, years)
    raw = hourly_grid(raw)
    missing = [c for c in RAW_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f'Live-compatible raw frame missing columns: {missing}')
    raw = raw.reindex(columns=list(RAW_COLUMNS)).astype(float)
    dcfg = data_config(config)
    features = make_features(raw, dcfg)
    from swx_transformer.data import FeatureScaler, StormDataset
    from swx_transformer.data import split_bounds
    bounds = split_bounds(dcfg)
    train_start, train_end = bounds['train']
    train_features = features.loc[(features.index >= train_start) & (features.index < train_end)]
    scaler = FeatureScaler.fit(train_features)
    values = scaler.transform(features)
    datasets = {name: StormDataset(raw, features, values, scaler, dcfg, name, bounds[name])
                for name in ('train', 'val', 'test')}
    target = raw['kp'].where(raw['kp'].between(0.0, 9.0)).shift(-config.horizon)
    parts = {}
    for name, dataset in datasets.items():
        positions = dataset.issue_positions
        parts[name] = (
            features.iloc[positions],
            target.iloc[positions].rename(config.horizon).to_frame(),
        )
    return {
        'raw': raw,
        'data_config': dcfg,
        'features': features,
        'scaler': scaler,
        'values': values,
        'parts': parts,
        'datasets': datasets,
        'bounds': bounds,
        'live_contract': {
            'raw_columns': list(RAW_COLUMNS),
            'kp_truth_source': 'GFZ_daily_file',
            'solar_indices_source': 'GFZ_daily_file',
            'solar_wind_source': 'OMNI2_hourly_archive',
            'dst_source': 'OMNI2_hourly_archive',
        },
    }


# ---------------------------------------------------------------------------
# Live feed normalisation and accumulation
# ---------------------------------------------------------------------------
def _read_table(accum_dir: Path, name: str) -> pd.DataFrame:
    for suffix in ('.parquet', '.pkl', '.pickle', '.json'):
        path = accum_dir / (name + suffix)
        if not path.exists():
            continue
        try:
            if suffix == '.parquet':
                import pyarrow  # noqa: F401
                df = pd.read_parquet(path)
            elif suffix == '.json':
                obj = json.loads(path.read_text(encoding='utf-8'))
                df = pd.DataFrame(obj)
                if 'time_tag' in df:
                    df['time_tag'] = pd.to_datetime(df['time_tag'], utc=True).dt.tz_localize(None)
                    df = df.set_index('time_tag')
            else:
                df = pd.read_pickle(path)
            if not isinstance(df, pd.DataFrame) or df.empty:
                continue
            if 'time_tag' in df.columns:
                df = df.copy()
                df['time_tag'] = pd.to_datetime(df['time_tag'], utc=True).dt.tz_localize(None)
                df = df.set_index('time_tag')
            if not isinstance(df.index, pd.DatetimeIndex):
                continue
            df = df.copy()
            if df.index.tz is not None:
                df.index = df.index.tz_convert('UTC').tz_localize(None)
            return df[~df.index.duplicated(keep='last')].sort_index()
        except Exception:
            continue
    return pd.DataFrame()


def _write_table(accum_dir: Path, name: str, df: pd.DataFrame) -> None:
    accum_dir.mkdir(parents=True, exist_ok=True)
    path = accum_dir / (name + '.pkl')
    tmp = path.with_suffix('.tmp')
    out = df.copy()
    if isinstance(out.index, pd.DatetimeIndex) and out.index.tz is not None:
        out.index = out.index.tz_convert('UTC').tz_localize(None)
    out.to_pickle(tmp)
    tmp.replace(path)


def _http_get(url: str, timeout: int = 60, retries: int = 3) -> bytes:
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                blob = resp.read()
            if len(blob) < 2:
                raise ValueError('empty response')
            return blob
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.0 + attempt)
    raise last if last is not None else RuntimeError(f'fetch failed: {url}')


def propagated_to_rtsw(blob: bytes) -> dict[str, pd.DataFrame]:
    """Convert the 7-day NOAA propagated-solar-wind feed to RTSW-like frames.

    The feed is a list-of-lists table with L1 observation ``time_tag`` and an
    auxiliary ballistic Earth-arrival ``propagated_time_tag``.  Values at the
    same ``time_tag`` match the RTSW 1-minute feeds exactly (verified on
    1427 overlapping minutes against the accumulated RTSW snapshot: zero
    difference for speed, density, bt/bz/by), so backfill is indexed by
    ``time_tag`` and merges cleanly into the same RTSW accumulation time
    base.  ``propagated_time_tag`` is deliberately ignored for indexing: it
    is a derived future timestamp (~41-67 min after ``time_tag``), whereas
    the L1 measurement itself is available at ``time_tag`` and is strictly
    causal under the ``index < issue_time`` cutoff.  Indexing backfill by
    ``propagated_time_tag`` would mix two time bases inside one accumulated
    table (duplicating and shifting the raw RTSW rows) instead of seeding
    the missing history.

    Note: OMNI2 archive rows are already time-shifted to the Earth nose,
    while live RTSW/propagated rows are indexed at L1 measurement time.
    That ~45 min time-base offset is a known, documented live-contract
    limitation; it does not leak future information because live rows are
    still cut strictly before the issue time.
    """
    obj = json.loads(blob.decode('utf-8'))
    if not obj:
        raise ValueError('empty propagated-solar-wind feed')
    if isinstance(obj[0], list):
        header = [str(x) for x in obj[0]]
        df = pd.DataFrame(obj[1:], columns=header)
    else:
        df = pd.DataFrame(obj)
    if df.empty or 'time_tag' not in df.columns:
        raise ValueError('propagated-solar-wind feed has no time_tag column')
    t = pd.to_datetime(df['time_tag'], utc=True, format='mixed').dt.tz_convert(None)
    df = df.drop(columns=[c for c in ('time_tag', 'propagated_time_tag') if c in df.columns]).copy()
    df.index = pd.DatetimeIndex(t)
    df = df[~df.index.duplicated(keep='last')].sort_index()
    for col in ('speed', 'density', 'bt', 'by', 'bz', 'bx'):
        if col not in df:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
    mag = pd.DataFrame(index=df.index)
    mag['bt'] = df['bt']
    mag['bz_gsm'] = df['bz']
    mag['by_gsm'] = df['by']
    mag['bx_gsm'] = df['bx']
    mag['active'] = True
    mag['overall_quality'] = 0
    wind = pd.DataFrame(index=df.index)
    wind['proton_speed'] = df['speed']
    wind['proton_density'] = df['density']
    wind['active'] = True
    wind['overall_quality'] = 0
    return {'mag': mag, 'wind': wind}


def _records_to_frame(blob: bytes, time_key: str = 'time_tag') -> pd.DataFrame:
    obj = json.loads(blob.decode('utf-8'))
    df = pd.DataFrame(obj)
    if df.empty:
        return df
    t = pd.to_datetime(df[time_key], utc=True, format='mixed').dt.tz_convert(None) if df[time_key].dtype == object else pd.to_datetime(df[time_key], utc=True).dt.tz_convert(None)
    df = df.drop(columns=[time_key]).copy()
    df.index = pd.DatetimeIndex(t)
    return df.sort_index()


def _filter_active_primary(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the active real-time spacecraft row; raw RTSW contains 3 sources."""
    if df.empty:
        return df
    out = df.copy()
    if 'active' in out.columns:
        active = out['active'].astype(str).str.lower().isin(['true', '1', 'yes'])
        if active.any():
            out = out.loc[active]
    if 'overall_quality' in out.columns:
        qual = pd.to_numeric(out['overall_quality'], errors='coerce')
        if (qual == 0).any():
            out = out.loc[qual == 0]
    return out


def _minute_hourly(series: pd.Series, min_minutes: int, valid: pd.Series | None = None) -> pd.Series:
    s = pd.to_numeric(series, errors='coerce').replace([np.inf, -np.inf], np.nan)
    if valid is not None:
        s = s.where(valid)
    minute = s.groupby(s.index.floor('min')).last()
    count = minute.resample('h').count()
    mean = minute.resample('h').mean()
    return mean.where(count >= int(min_minutes))


def normalize_rtsw(mag: pd.DataFrame, wind: pd.DataFrame, *, min_minutes: int = 30) -> pd.DataFrame:
    """Hourly RTSW averages from the active primary spacecraft only."""
    out_parts = []
    if mag is not None and not mag.empty:
        m = _filter_active_primary(mag)
        cols = {}
        bt = pd.to_numeric(m.get('bt'), errors='coerce') if 'bt' in m else pd.Series(np.nan, index=m.index)
        bz = pd.to_numeric(m.get('bz_gsm'), errors='coerce') if 'bz_gsm' in m else pd.Series(np.nan, index=m.index)
        by = pd.to_numeric(m.get('by_gsm'), errors='coerce') if 'by_gsm' in m else pd.Series(np.nan, index=m.index)
        ok_bt = bt.where((bt >= 0) & (bt < 999.9))
        ok_bz = bz.where(bz.abs() < 999.9)
        ok_by = by.where(by.abs() < 999.9)
        cols['bt'] = _minute_hourly(ok_bt, min_minutes)
        cols['bz_gsm'] = _minute_hourly(ok_bz, min_minutes)
        cols['by_gsm'] = _minute_hourly(ok_by, min_minutes)
        mag_hourly = pd.DataFrame(cols)
        mag_ok = mag_hourly[['bt', 'bz_gsm']].notna().all(axis=1)
        mag_hourly.loc[~mag_ok, ['bt', 'bz_gsm', 'by_gsm']] = np.nan
        out_parts.append(mag_hourly)
    if wind is not None and not wind.empty:
        w = _filter_active_primary(wind)
        speed = pd.to_numeric(w.get('proton_speed'), errors='coerce') if 'proton_speed' in w else pd.Series(np.nan, index=w.index)
        dens = pd.to_numeric(w.get('proton_density'), errors='coerce') if 'proton_density' in w else pd.Series(np.nan, index=w.index)
        ok_speed = speed.where((speed > 0) & (speed < 9999.0))
        ok_dens = dens.where((dens >= 0) & (dens < 999.9))
        wind_hourly = pd.DataFrame({
            'speed': _minute_hourly(ok_speed, min_minutes),
            'density': _minute_hourly(ok_dens, min_minutes),
        })
        wind_ok = wind_hourly[['speed', 'density']].notna().all(axis=1)
        wind_hourly.loc[~wind_ok, ['speed', 'density']] = np.nan
        out_parts.append(wind_hourly)
    if not out_parts:
        return pd.DataFrame(columns=['speed', 'density', 'bt', 'by_gsm', 'bz_gsm'])
    return pd.concat(out_parts, axis=1).sort_index()


def normalize_dst(df: pd.DataFrame) -> pd.Series:
    if df is None or df.empty or 'dst' not in df:
        return pd.Series(dtype=float, name='dst')
    s = pd.to_numeric(df['dst'], errors='coerce').replace([np.inf, -np.inf], np.nan)
    s = s[s.abs() < 2000.0]
    s = s[~s.index.duplicated(keep='last')].sort_index()
    if s.empty:
        return pd.Series(dtype=float, name='dst')
    s.index = s.index.floor('h')
    return s.groupby(level=0).last().rename('dst')


def normalize_kp_est(df: pd.DataFrame) -> pd.Series:
    if df is None or df.empty or 'Kp' not in df:
        return pd.Series(dtype=float, name='kp_est')
    s = pd.to_numeric(df['Kp'], errors='coerce')
    s = s[(s >= 0) & (s <= 9)]
    if s.empty:
        return pd.Series(dtype=float, name='kp_est')
    s.index = s.index.floor('3h')
    return s.groupby(level=0).last().rename('kp_est')


def refresh_live_state(data_dir: str | Path, state_dir: str | Path, *, timeout: int = 60) -> dict:
    """Fetch all live feeds into ``state_dir/live`` and append accumulations.

    Network failures are recorded per feed and do not delete cached state.
    Returns a JSON-serialisable report with row counts and last timestamps.
    """
    state = Path(state_dir)
    live_dir = state / 'live'
    accum = live_dir / 'accum'
    accum.mkdir(parents=True, exist_ok=True)
    report = {'refreshed_utc': pd.Timestamp.now(tz='UTC').isoformat(timespec='seconds'), 'ok': {}, 'errors': {}}
    raw_frames: dict[str, pd.DataFrame] = {}
    for name in ('rtsw_mag', 'rtsw_wind', 'kp_est', 'kyoto_dst'):
        try:
            blob = _http_get(LIVE_FEEDS[name], timeout=timeout)
            df = _records_to_frame(blob)
            if df.empty:
                raise ValueError('empty feed')
            if name in ('rtsw_mag', 'rtsw_wind'):
                df = _filter_active_primary(df)
                if df.empty:
                    raise ValueError('no active primary rows')
            raw_frames[name] = df
            accum_name = {'rtsw_mag': 'rtsw_mag_1m', 'rtsw_wind': 'rtsw_wind_1m',
                          'kp_est': 'kp_est', 'kyoto_dst': 'kyoto_dst'}[name]
            old = _read_table(accum, accum_name)
            combined = pd.concat([old, df]) if not old.empty else df
            combined = combined[~combined.index.duplicated(keep='last')].sort_index()
            _write_table(accum, accum_name, combined)
            report['ok'][name] = {
                'fetched_rows': int(len(df)),
                'total_rows': int(len(combined)),
                'last_utc': pd.Timestamp(combined.index[-1]).isoformat(),
            }
        except Exception as exc:  # noqa: BLE001
            report['errors'][name] = f'{type(exc).__name__}: {exc}'
    # 7-day propagated solar-wind product: backfill/seed RTSW accumulations so
    # the 72h causal context can be satisfied immediately after first refresh.
    # Existing RTSW rows take precedence on overlapping timestamps.
    try:
        blob = _http_get(LIVE_FEEDS['propagated_solar_wind'], timeout=timeout)
        backfill = propagated_to_rtsw(blob)
        for key, accum_name in (('mag', 'rtsw_mag_1m'), ('wind', 'rtsw_wind_1m')):
            bf = backfill[key]
            old = _read_table(accum, accum_name)
            combined = pd.concat([bf, old]) if not old.empty else bf
            combined = combined[~combined.index.duplicated(keep='last')].sort_index()
            _write_table(accum, accum_name, combined)
            report['ok'][f'propagated_{key}'] = {
                'fetched_rows': int(len(bf)),
                'total_rows': int(len(combined)),
                'first_utc': pd.Timestamp(combined.index[0]).isoformat(),
                'last_utc': pd.Timestamp(combined.index[-1]).isoformat(),
            }
    except Exception as exc:  # noqa: BLE001
        report['errors']['propagated_solar_wind'] = f'{type(exc).__name__}: {exc}'
    # GFZ daily file: keep the raw text snapshot atomically.
    try:
        blob = _http_get(LIVE_FEEDS['gfz'], timeout=max(timeout, 90))
        parsed = parse_gfz_text(blob.decode('utf-8', errors='replace'))
        if parsed['kp'].empty:
            raise ValueError('invalid GFZ payload')
        dest = live_dir / 'gfz_latest.txt'
        tmp = dest.with_suffix('.tmp')
        tmp.write_bytes(blob)
        tmp.replace(dest)
        report['ok']['gfz'] = {
            'kp_last_utc': pd.Timestamp(parsed['kp'].index[-1]).isoformat(),
            'daily_last': str(parsed['daily'].index[-1].date()) if len(parsed['daily']) else None,
        }
    except Exception as exc:  # noqa: BLE001
        report['errors']['gfz'] = f'{type(exc).__name__}: {exc}'
    # NOAA 10cm flux is diagnostic only; keep optional.
    try:
        blob = _http_get(LIVE_FEEDS['f107_10cm'], timeout=timeout)
        obj = json.loads(blob.decode('utf-8'))
        (live_dir / 'f107_10cm.json').write_text(json.dumps(obj, indent=2), encoding='utf-8')
        report['ok']['f107_10cm'] = obj
    except Exception as exc:  # noqa: BLE001
        report['errors']['f107_10cm'] = f'{type(exc).__name__}: {exc}'
    report_path = live_dir / 'last_refresh.json'
    tmp = report_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(report_path)
    return report


def load_live_state_hourly(data_dir: str | Path, state_dir: str | Path, *, min_minutes: int = 30,
                           as_of: pd.Timestamp | None = None) -> dict:
    """Return normalised hourly live feeds available strictly before issue time."""
    state = Path(state_dir)
    accum = state / 'live' / 'accum'
    mag = _read_table(accum, 'rtsw_mag_1m')
    wind = _read_table(accum, 'rtsw_wind_1m')
    kp_est = _read_table(accum, 'kp_est')
    kyoto = _read_table(accum, 'kyoto_dst')
    if as_of is not None:
        cutoff = pd.Timestamp(as_of)
        if cutoff.tzinfo is not None:
            cutoff = cutoff.tz_convert('UTC').tz_localize(None)
        # Only complete hourly intervals strictly before the issue timestamp.
        mag = mag.loc[mag.index < cutoff] if not mag.empty else mag
        wind = wind.loc[wind.index < cutoff] if not wind.empty else wind
        kp_est = kp_est.loc[kp_est.index < cutoff] if not kp_est.empty else kp_est
        kyoto = kyoto.loc[kyoto.index < cutoff] if not kyoto.empty else kyoto
    rtsw = normalize_rtsw(mag, wind, min_minutes=min_minutes)
    dst = normalize_dst(kyoto)
    kp_est_s = normalize_kp_est(kp_est)
    return {'rtsw': rtsw, 'dst': dst, 'kp_est': kp_est_s,
            'raw_counts': {'mag': len(mag), 'wind': len(wind), 'kp_est': len(kp_est), 'kyoto_dst': len(kyoto)}}


def build_live_frame(data_dir: str | Path, state_dir: str | Path, *,
                     as_of=None, min_minutes: int = 30, use_live: bool = True) -> tuple[pd.DataFrame, dict]:
    """Construct a causal raw hourly frame for a live or replay issue time.

    The returned raw frame ends at ``issue_time`` inclusive; because the model
    applies ``observation_lag_hours=1``, the issue row only uses observations
    through the previous hourly interval.  Archive data are never extended
    with synthetic fill.  In live mode independently refreshed RTSW/Kyoto
    feeds override the archive tail; in replay mode (``use_live=False``) only
    the package archive + packaged GFZ snapshot are used, giving a parity
    reference for historical validation/test rows.
    """
    data_dir = Path(data_dir)
    state = Path(state_dir)
    issue_time = pd.Timestamp.now(tz='UTC').tz_localize(None) if as_of is None else pd.Timestamp(as_of)
    if issue_time.tzinfo is not None:
        issue_time = issue_time.tz_convert('UTC').tz_localize(None)
    issue_time = issue_time.floor('h')
    years = list(range(1995, issue_time.year + 1))
    archive = load_live_compatible_archive(data_dir, years)
    archive = archive.loc[archive.index <= issue_time]
    idx = pd.date_range(archive.index.min(), issue_time, freq='h', name='time')
    frame = archive.reindex(idx)
    # Kp / solar indices from refreshed GFZ snapshot (live) or packaged GFZ (replay).
    gfz, gfz_source = load_gfz_snapshot(data_dir, state if use_live else None)
    closed_kp = gfz['kp'].loc[gfz['kp'].index + pd.Timedelta(hours=3) <= issue_time]
    frame['kp'] = expand_gfz_kp(closed_kp, idx)
    frame['kp_source'] = np.where(frame['kp'].notna(), 'GFZ_daily', 'missing')
    frame['sunspot_number_raw'] = expand_daily_delayed_source(gfz['daily']['sn'], idx)
    frame['solar_flux_f107_raw'] = expand_daily_delayed_source(gfz['daily']['f107'], idx)
    if use_live:
        live = load_live_state_hourly(data_dir, state, min_minutes=min_minutes, as_of=issue_time)
        rtsw = live['rtsw'].reindex(idx)
        dst_live = live['dst'].reindex(idx)
        frame['kp_est'] = live['kp_est'].reindex(idx)
        raw_counts = dict(live['raw_counts'])
        # Provisional NOAA planetary Kp may fill only bins already closed by
        # issue_time and only where the authoritative GFZ snapshot has no bin.
        provisional = live['kp_est']
        if len(provisional):
            provisional = provisional.loc[
                provisional.index + pd.Timedelta(hours=3) <= issue_time]
        if len(provisional):
            prov_expanded = pd.Series(
                provisional.reindex(idx.floor('3h')).to_numpy(dtype=float), index=idx)
            fill = frame['kp'].isna() & prov_expanded.notna()
            frame.loc[fill, 'kp'] = prov_expanded.loc[fill]
            frame.loc[fill, 'kp_source'] = 'NOAA_SWPC_preliminary_Kp'
    else:
        rtsw = pd.DataFrame(np.nan, index=idx, columns=['speed', 'density', 'bt', 'by_gsm', 'bz_gsm'])
        dst_live = pd.Series(np.nan, index=idx, name='dst')
        frame['kp_est'] = np.nan
        raw_counts = {'mag': 0, 'wind': 0, 'kp_est': 0, 'kyoto_dst': 0}
    if 'kp_est' not in frame:
        frame['kp_est'] = np.nan
    wind_ok = rtsw.reindex(columns=['speed', 'density']).notna().all(axis=1)
    mag_ok = rtsw.reindex(columns=['bt', 'bz_gsm']).notna().all(axis=1)
    for col in ('speed', 'density'):
        frame[col] = frame[col].where(~wind_ok, rtsw[col])
    for col in ('bt', 'by_gsm', 'bz_gsm'):
        frame[col] = frame[col].where(~mag_ok, rtsw[col])
    dst_ok = dst_live.notna()
    frame['dst'] = frame['dst'].where(~dst_ok, dst_live)
    frame['wind_source'] = np.where(wind_ok, 'NOAA_RTSW',
                                    np.where(frame['speed'].notna() & frame['density'].notna(),
                                             'OMNI2_archive', 'missing'))
    frame['mag_source'] = np.where(mag_ok, 'NOAA_RTSW',
                                   np.where(frame['bt'].notna() & frame['bz_gsm'].notna(),
                                            'OMNI2_archive', 'missing'))
    frame['dst_source'] = np.where(dst_ok, 'NOAA_Kyoto',
                                  np.where(frame['dst'].notna(), 'OMNI2_archive', 'missing'))

    def last_valid(col):
        s = frame[col].dropna()
        return s.index[-1].isoformat() if len(s) else None

    meta = {
        'mode': 'live_snapshot' if use_live else 'replay_archive',
        'archive_revision_aware': False,
        'issue_time_utc': issue_time.isoformat(),
        'frame_last_utc': idx[-1].isoformat(),
        'gfz_source': gfz_source,
        'raw_counts': raw_counts,
        'wind_last_utc': last_valid('speed'),
        'mag_last_utc': last_valid('bz_gsm'),
        'dst_last_utc': last_valid('dst'),
        'kp_last_closed_utc': last_valid('kp'),
        'live_state_last_refresh': None,
    }
    last_refresh = state / 'live' / 'last_refresh.json'
    if use_live and last_refresh.exists():
        try:
            meta['live_state_last_refresh'] = json.loads(
                last_refresh.read_text(encoding='utf-8')).get('refreshed_utc')
        except Exception:
            pass
    return frame, meta

def _last_raw_summary(frame: pd.DataFrame, latest_ts: pd.Timestamp) -> dict:
    """Describe the raw row actually used at the latest usable hour."""
    out = {}
    if latest_ts not in frame.index:
        return {'time_utc': None, 'missing': True}
    row = frame.loc[latest_ts]
    out['time_utc'] = latest_ts.isoformat()
    out['missing'] = True
    for col in ('speed', 'density', 'bt', 'by_gsm', 'bz_gsm', 'dst', 'kp'):
        val = row.get(col, np.nan)
        out[col] = None if not math.isfinite(float(val)) else float(val)
    for col in ('wind_source', 'mag_source', 'dst_source'):
        if col in row:
            out[col] = None if pd.isna(row[col]) else str(row[col])
    return out


def _kp_freshness(frame: pd.DataFrame, issue_time: pd.Timestamp) -> dict:
    """Latest completed GFZ Kp bin and its age since bin close."""
    if 'kp' not in frame:
        return {'last_bin_start_utc': None, 'age_hours_since_close': None, 'last_valid_raw_utc': None}
    s = frame['kp']
    s = s.loc[s.index < issue_time] if len(s) else s
    valid = s.dropna()
    if valid.empty:
        return {'last_bin_start_utc': None, 'age_hours_since_close': None, 'last_valid_raw_utc': None}
    last_raw_ts = pd.Timestamp(valid.index[-1])
    bin_start = last_raw_ts.floor('3h')
    bin_close = bin_start + pd.Timedelta(hours=3)
    age = float((issue_time - bin_close).total_seconds() / 3600.0)
    last_source = None
    if 'kp_source' in frame.columns and last_raw_ts in frame.index:
        val = frame.loc[last_raw_ts, 'kp_source']
        last_source = None if pd.isna(val) else str(val)
    return {
        'last_bin_start_utc': bin_start.isoformat(),
        'last_bin_close_utc': bin_close.isoformat(),
        'last_valid_raw_utc': last_raw_ts.isoformat(),
        'age_hours_since_close': age,
        'last_source': last_source,
    }


def issue_quality(frame: pd.DataFrame, features: pd.DataFrame, issue_time, config,
                  *, mode: str = 'live', meta: dict | None = None) -> dict:
    """Explicit causal/freshness diagnostics for a live issue row.

    The model requires ``context_length`` hours of causal context and the
    training eligibility thresholds (solar-wind coverage and age).  In live
    mode we additionally require the latest usable raw observations to come
    from the live RTSW / Kyoto feeds, all critical channels to be finite at
    the issue row, and the GFZ Kp / daily solar indices to be fresh.  Failure
    is fail-closed: callers must not emit a probability as if it were current.
    """
    issue_time = pd.Timestamp(issue_time)
    if issue_time.tzinfo is not None:
        issue_time = issue_time.tz_convert('UTC').tz_localize(None)
    reasons: list[str] = []
    details: dict = {}
    if issue_time not in features.index:
        return {
            'ok': False, 'status': 'stale',
            'reasons': ['issue_time_not_in_features'],
            'sources': {}, 'details': {'issue_time_utc': issue_time.isoformat()},
            'mode': mode,
        }
    pos = int(features.index.get_loc(issue_time))
    if pos < int(config.context_length) - 1:
        return {
            'ok': False, 'status': 'stale',
            'reasons': ['insufficient_context_length'],
            'context_rows_available': pos + 1,
            'required_context_rows': int(config.context_length),
            'sources': {}, 'details': {'issue_time_utc': issue_time.isoformat()},
            'mode': mode,
        }
    window = features.iloc[pos - int(config.context_length) + 1:pos + 1]
    good = window[['speed', 'bz_gsm']].notna().all(axis=1)
    coverage = float(good.mean())
    if coverage < float(config.min_wind_coverage):
        reasons.append('context_wind_coverage_below_threshold')
        details['coverage'] = coverage
    last_good = None
    for t, flag in good.items():
        if flag:
            last_good = t
    if last_good is None:
        age = float('inf')
        reasons.append('no_recent_wind_observation')
        details['age_hours_including_lag'] = None
    else:
        age = float((issue_time - last_good).total_seconds() / 3600.0) + float(config.observation_lag_hours)
        details['age_hours_including_lag'] = age
        if age > float(config.max_wind_age_hours):
            reasons.append('wind_age_above_threshold')

    # Critical feature channels must be finite at the issue row itself.
    critical_features = [
        'speed', 'density', 'bt', 'bz_gsm', 'by_gsm', 'dst', 'kp_available',
        'sunspot_number_raw_delayed_2d', 'solar_flux_f107_raw_delayed_2d',
    ]
    issue_row = features.loc[issue_time]
    missing_features = []
    for c in critical_features:
        if c not in issue_row:
            missing_features.append(c)
            continue
        val = pd.to_numeric(pd.Series([issue_row[c]]), errors='coerce').iloc[0]
        if not np.isfinite(val):
            missing_features.append(c)
    if missing_features:
        reasons.append('critical_features_missing')
        details['missing_features'] = missing_features

    # Latest raw observation interval used by feature row at issue_time.
    latest_raw_ts = issue_time - pd.Timedelta(hours=int(config.observation_lag_hours))
    raw_summary = _last_raw_summary(frame, latest_raw_ts)
    raw_critical = ['speed', 'density', 'bt', 'by_gsm', 'bz_gsm', 'dst']
    missing_raw = [c for c in raw_critical if raw_summary.get(c) is None]
    if missing_raw:
        reasons.append('latest_raw_observation_missing')
        details['missing_latest_raw'] = missing_raw
    if mode == 'live':
        source_missing = []
        if raw_summary.get('wind_source') != 'NOAA_RTSW':
            source_missing.append('wind')
        if raw_summary.get('mag_source') != 'NOAA_RTSW':
            source_missing.append('mag')
        if raw_summary.get('dst_source') != 'NOAA_Kyoto':
            source_missing.append('dst')
        if source_missing:
            reasons.append('live_feed_source_not_fresh')
            details['non_live_sources'] = source_missing
            details['latest_sources'] = {
                'wind': raw_summary.get('wind_source'),
                'mag': raw_summary.get('mag_source'),
                'dst': raw_summary.get('dst_source'),
            }

    kp_info = _kp_freshness(frame, issue_time)
    max_kp_age = float(getattr(config, 'max_kp_age_hours_since_close', 12.0))
    details['kp'] = kp_info
    if kp_info.get('age_hours_since_close') is None:
        reasons.append('kp_missing')
    elif float(kp_info['age_hours_since_close']) > max_kp_age:
        reasons.append('kp_stale')
        details['kp_max_age_hours'] = max_kp_age

    # Raw source last-valid table (strictly before issue time, causal view).
    raw_window = frame.loc[frame.index < issue_time]
    sources = {}
    for col in ('speed', 'density', 'bt', 'by_gsm', 'bz_gsm', 'dst', 'kp'):
        s = raw_window[col].dropna() if col in raw_window else pd.Series(dtype=float)
        if len(s):
            last = pd.Timestamp(s.index[-1])
            sources[col] = {
                'last_utc': last.isoformat(),
                'age_hours': float((issue_time - last).total_seconds() / 3600.0),
            }
        else:
            sources[col] = {'last_utc': None, 'age_hours': None}

    return {
        'ok': not reasons,
        'status': 'ok' if not reasons else 'stale',
        'reasons': sorted(set(reasons)),
        'mode': mode,
        'issue_time_utc': issue_time.isoformat(),
        'context_rows_available': int(pos + 1),
        'required_context_rows': int(config.context_length),
        'coverage_72h': coverage,
        'last_wind_age_hours_including_lag': age if math.isfinite(age) else None,
        'thresholds': {
            'min_wind_coverage': float(config.min_wind_coverage),
            'max_wind_age_hours': float(config.max_wind_age_hours),
            'observation_lag_hours': int(config.observation_lag_hours),
            'max_kp_age_hours_since_close': max_kp_age,
        },
        'sources': sources,
        'latest_raw': raw_summary,
        'details': details,
    }


def context_quality_live(frame: pd.DataFrame, features: pd.DataFrame, config, *, mode: str = 'live') -> dict:
    """Quality diagnostics at the final frame timestamp, without raising."""
    if features.empty:
        return {'ok': False, 'status': 'stale', 'reasons': ['empty_features']}
    return issue_quality(frame, features, features.index[-1], config, mode=mode)
