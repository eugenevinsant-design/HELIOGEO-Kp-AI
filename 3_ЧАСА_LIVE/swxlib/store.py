"""Лейаут хранилища."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

from . import config


class Store:
    def __init__(self, root: str | Path | None = None):
        self.root = config.data_root(root)
        for sub in (
            "warehouse/srs",
            "warehouse/events",
            "warehouse/sgas",
            "warehouse/dayind",
            "warehouse/dayobs",
            "warehouse/daypre",
            "warehouse/forecast",
            "warehouse/discussion",
            "warehouse/rsga",
            "annual/dpd",
            "annual/dgd",
            "annual/dsd",
            "donki",
            "omni",
            "omni_min",
            "warehouse/goes_part",
            "warehouse/goesjson",
            "warehouse/goes_nc",
            "warehouse/ace",
            "warehouse/dscovr",
            "warehouse/solar1",
            "gfz",
            "dst",
            "live",
            "meta",
        ):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    def daily(self, product: str, d: date) -> Path:
        name = {
            "srs": f"{d:%Y%m%d}SRS.txt",
            "events": f"{d:%Y%m%d}events.txt",
            "sgas": f"{d:%Y%m%d}SGAS.txt",
            "dayind": f"{d:%Y%m%d}dayind.txt",
            "dayobs": f"{d:%Y%m%d}dayobs.txt",
            "daypre": f"{d:%Y%m%d}daypre.txt",
        }[product]
        return self.root / "warehouse" / product / f"{d:%Y}" / name

    def forecast(self, d: date, hhmm: str = "0030") -> Path:
        return (
            self.root
            / "warehouse"
            / "forecast"
            / f"{d:%Y}"
            / f"{d:%Y%m%d}{hhmm}three_day_forecast.txt"
        )

    def discussion(self, d: date, hhmm: str = "0030") -> Path:
        return (
            self.root
            / "warehouse"
            / "discussion"
            / f"{d:%Y}"
            / f"{d:%Y%m%d}{hhmm}forecast_discussion.txt"
        )

    def rsga(self, d: date) -> Path:
        return self.root / "warehouse" / "rsga" / f"{d:%Y}" / f"{d:%Y%m%d}RSGA.txt"

    def annual(self, kind: str, year: int, quarter: int | None = None) -> Path:
        if quarter:
            fname = f"{year}Q{quarter}_{kind.upper()}.txt"
        else:
            fname = f"{year}_{kind.upper()}.txt"
        return self.root / "annual" / kind / fname

    def omni(self, year: int) -> Path:
        return self.root / "omni" / f"omni2_{year}.dat"

    def omni_min(self, year: int, month: int) -> Path:
        return self.root / "omni_min" / f"omni_min{year:04d}{month:02d}.asc"

    def goes_part(self, d: date, which: str = "Gp") -> Path:
        return self.root / "warehouse" / "goes_part" / f"{d:%Y}" / f"{d:%Y%m%d}_{which}_part_5m.txt"

    def goes_json(self, d: date, kind: str) -> Path:
        return self.root / "warehouse" / "goesjson" / f"{d:%Y}" / f"{d:%Y%m%d}_{kind}.json"

    def ace(self, d: date, kind: str) -> Path:
        name = "ace_mag_1m.txt" if kind == "mag" else "ace_swepam_1m.txt"
        return self.root / "warehouse" / "ace" / f"{d:%Y}" / f"{d:%Y%m%d}_{name}"

    def dscovr(self, d: date, kind: str, filename: str) -> Path:
        return self.root / "warehouse" / "dscovr" / kind / f"{d:%Y}" / filename

    def dscovr_glob(self, d: date, kind: str) -> list[Path]:
        tag = "m1m" if kind == "mag" else "f1m"
        folder = self.root / "warehouse" / "dscovr" / kind / f"{d:%Y}"
        if not folder.exists():
            return []
        return sorted(folder.glob(f"oe_{tag}_dscovr_s{d:%Y%m%d}*.nc"))

    def solar1_json(self, d: date, kind: str) -> Path:
        return self.root / "warehouse" / "solar1" / f"{d:%Y}" / f"{d:%Y%m%d}_{kind}.json"

    def goes_nc(self, instrument: str, sat: str, d: date, filename: str) -> Path:
        return (
            self.root
            / "warehouse"
            / "goes_nc"
            / instrument
            / sat
            / f"{d:%Y}"
            / filename
        )

    def goes_nc_glob(self, instrument: str, d: date) -> list[Path]:
        root = self.root / "warehouse" / "goes_nc" / instrument
        if not root.exists():
            return []
        found = []
        for sat_dir in root.iterdir():
            folder = sat_dir / f"{d:%Y}"
            if not folder.exists():
                continue
            found.extend(sorted(folder.glob(f"*_{d:%Y%m%d}_*.nc")))
            found.extend(sorted(folder.glob(f"*_d{d:%Y%m%d}_*.nc")))
        return found

    def donki(self, kind: str, year: int, month: int) -> Path:
        return self.root / "donki" / f"{kind}_{year:04d}-{month:02d}.json"

    def dst(self, year: int, month: int, level: str = "realtime") -> Path:
        return self.root / "dst" / f"dst{year:04d}{month:02d}_{level}.for.request"

    def gfz_kp(self) -> Path:
        return self.root / "gfz" / "Kp_ap_Ap_SN_F107_since_1932.txt"

    def live(self, name: str) -> Path:
        return self.root / "live" / name

    def log_path(self) -> Path:
        return self.root / "meta" / "download_log.jsonl"


def as_date(value) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    s = str(value).strip().replace("Z", "")
    if "T" in s:
        s = s.split("T", 1)[0]
    return date.fromisoformat(s)
