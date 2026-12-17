"""NCEI GOES-R SEISS 5-min NetCDF через h5py (NetCDF4 считаем за HDF5)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

_J2000 = datetime(2000, 1, 1, 12, 0, tzinfo=timezone.utc)
_FILL = 1.0e20


def _times(arr) -> list[datetime]:
    out = []
    for raw in arr:
        try:
            v = float(raw)
        except (TypeError, ValueError):
            continue
        if v < 0 or v > 1e12:
            continue
        out.append(_J2000 + timedelta(seconds=v))
    return out


def _valid(val) -> float | None:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    if v != v or abs(v) >= _FILL or v < 0:
        return None
    return v


def parse_mpsh(path: Path | str, window=None) -> list[dict]:
    try:
        import h5py
    except ImportError:
        return []
    lo, hi = window if window else (None, None)
    rows = []
    try:
        with h5py.File(path, "r") as f:
            tds = f["L2_SciData_TimeStamp"] if "L2_SciData_TimeStamp" in f else f.get("time")
            flux = f.get("AvgIntElectronFlux")
            if tds is None or flux is None:
                return []
            times = _times(tds[()])
            arr = flux[()]
    except OSError:
        return []
    for i, t in enumerate(times):
        if lo and t < lo:
            continue
        if hi and t > hi:
            continue
        vals = [_valid(v) for v in arr[i].ravel()]
        vals = [v for v in vals if v is not None]
        rows.append({"time": t.isoformat(), "electron_gt2": max(vals) if vals else None})
    return rows


def _band_sum(flux_sc, e_lo, e_hi, thr_keV):
    total = 0.0
    any_ok = False
    nchan = min(len(flux_sc), len(e_lo), len(e_hi))
    for c in range(nchan):
        el, eh, fl = _valid(e_lo[c]), _valid(e_hi[c]), _valid(flux_sc[c])
        if el is None or eh is None or fl is None or eh <= el:
            continue
        if el >= thr_keV:
            total += fl * (eh - el)
            any_ok = True
    return total if any_ok else None


def parse_sgps(path: Path | str, window=None) -> list[dict]:
    """Official integral is >500 MeV. >10 and >100 MeV = sum(diff * ΔE)."""
    try:
        import h5py
    except ImportError:
        return []
    lo, hi = window if window else (None, None)
    try:
        with h5py.File(path, "r") as f:
            tds = f["L2_SciData_TimeStamp"] if "L2_SciData_TimeStamp" in f else f.get("time")
            diff = f.get("AvgDiffProtonFlux")
            low = f.get("DiffProtonLowerEnergy")
            high = f.get("DiffProtonUpperEnergy")
            integ = f.get("AvgIntProtonFlux")
            if tds is None or diff is None or low is None or high is None:
                return []
            times = _times(tds[()])
            darr, lo_e, hi_e = diff[()], low[()], high[()]
            iarr = integ[()] if integ is not None else None
    except OSError:
        return []
    rows = []
    for i, t in enumerate(times):
        if lo and t < lo:
            continue
        if hi and t > hi:
            continue
        sl = darr[i]
        if sl.ndim == 1:
            sl = sl.reshape(1, -1)
        p10s, p100s, p500s = [], [], []
        for s in range(sl.shape[0]):
            e_lo = lo_e[s] if lo_e.ndim > 1 else lo_e
            e_hi = hi_e[s] if hi_e.ndim > 1 else hi_e
            v10 = _band_sum(sl[s], e_lo, e_hi, 10000.0)
            v100 = _band_sum(sl[s], e_lo, e_hi, 100000.0)
            if v10 is not None:
                p10s.append(v10)
            if v100 is not None:
                p100s.append(v100)
            if iarr is not None:
                v500 = _valid(iarr[i][s] if iarr.ndim > 1 else iarr[i])
                if v500 is not None:
                    p500s.append(v500)
        rows.append(
            {
                "time": t.isoformat(),
                "proton_gt10": max(p10s) if p10s else None,
                "proton_gt100": max(p100s) if p100s else None,
                "proton_gt500": max(p500s) if p500s else None,
            }
        )
    return rows
