"""Пути, URLы"""

from __future__ import annotations

import os
from pathlib import Path

NCEI = "https://www.ngdc.noaa.gov/stp/space-weather/swpc-products"
SWPC = "https://services.swpc.noaa.gov"
DONKI = "https://kauai.ccmc.gsfc.nasa.gov/DONKI/WS/get"
SPDF = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni"
SPDF_HRO = "https://spdf.gsfc.nasa.gov/pub/data/omni/high_res_omni"
UMBRA_PART = "https://umbra.nascom.nasa.gov/pub/sdb/goes/particle"
UMBRA_ACE = "https://umbra.nascom.nasa.gov/pub/sdb/ace/daily"
UMBRA_DSCOVR = "https://umbra.nascom.nasa.gov/pub/sdb/dscovr"
GOES_PART_MIRROR_END = (2020, 3, 9)
NCEI_GOES_R = "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes"
GOES_R_SATS = ("g18", "g16", "g19", "g17")
GFZ_KP = "https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt"
KYOTO = "https://wdc.kugi.kyoto-u.ac.jp"

# Daily NCEI products: {ncei_dir}/{YYYY}/{MM}/{filename}
NCEI_DAILY = {
    "srs": ("daily_reports/solar_region_summaries", "{ymd}SRS.txt"),
    "events": ("daily_reports/solar_event_reports", "{ymd}events.txt"),
    "sgas": ("daily_reports/solar_geophysical_activity_summaries", "{ymd}SGAS.txt"),
    "dayind": ("daily_reports/space_weather_indices", "{ymd}dayind.txt"),
    "dayobs": ("daily_reports/summary_space_weather_observations", "{ymd}dayobs.txt"),
    "daypre": ("daily_reports/daypre", "{ymd}daypre.txt"),
}

# Forecast Discussion exists on NCEI from 2024-03-01 (0030 and 1230 UTC).
DISCUSSION_START = (2024, 3, 1)

NCEI_ANNUAL = {
    "dpd": "annual_reports/daily_solar_indices_summaries/daily_particle_data",
    "dgd": "annual_reports/daily_solar_indices_summaries/daily_geomagnetic_data",
    "dsd": "annual_reports/daily_solar_indices_summaries/daily_solar_data",
}

# Live snapshots (cron / --update). Stored under data/live/
LIVE_FILES = {
    "solar_regions.json": f"{SWPC}/json/solar_regions.json",
    "edited_events.json": f"{SWPC}/json/edited_events.json",
    "alerts.json": f"{SWPC}/products/alerts.json",
    "noaa_scales.json": f"{SWPC}/products/noaa-scales.json",
    "kp.json": f"{SWPC}/products/noaa-planetary-k-index.json",
    "kp_forecast.json": f"{SWPC}/products/noaa-planetary-k-index-forecast.json",
    "kyoto_dst.json": f"{SWPC}/products/kyoto-dst.json",
    "srs.txt": f"{SWPC}/text/srs.txt",
    "events.txt": f"{SWPC}/text/solar-geophysical-event-reports.txt",
    "sgas.txt": f"{SWPC}/text/sgas.txt",
    "three_day_forecast.txt": f"{SWPC}/text/3-day-forecast.txt",
    "discussion.txt": f"{SWPC}/text/discussion.txt",
    "goes_electrons_1day.json": f"{SWPC}/json/goes/primary/integral-electrons-1-day.json",
    "goes_protons_1day.json": f"{SWPC}/json/goes/primary/integral-protons-1-day.json",
    "goes_electrons_7day.json": f"{SWPC}/json/goes/primary/integral-electrons-7-day.json",
    "goes_protons_7day.json": f"{SWPC}/json/goes/primary/integral-protons-7-day.json",
    "rtsw_mag_1m.json": f"{SWPC}/json/rtsw/rtsw_mag_1m.json",
    "rtsw_wind_1m.json": f"{SWPC}/json/rtsw/rtsw_wind_1m.json",
}

# Earth-directed heuristic (DONKI lon/lat/half-angle, degrees)
EARTH_DIRECTED_LON_PAD = 15.0
HALO_HALF_ANGLE = 60.0  # full width >= 120°

# Quiet-day fluence floors used only when no event list is available
FLUENCE_SEP_GT10 = 1.0e6  # p/(cm2 sr day); well above quiet ~1e4
FLUENCE_SEP_GT100 = 1.0e4


def data_root(explicit: str | os.PathLike | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get("SWX_DATA")
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parent.parent / "data"
