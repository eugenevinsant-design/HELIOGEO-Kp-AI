"""Проверить архив 3-day-forecast SWPC."""

import urllib.request

CANDIDATES = [
    "https://services.swpc.noaa.gov/text/3-day-forecast.txt",
    "https://ftp.swpc.noaa.gov/pub/forecasts/3-day-forecast/",
    "https://services.swpc.noaa.gov/products/forecast-discussion.txt",
    "https://services.swpc.noaa.gov/text/advisory-outlook.txt",
]


def main() -> None:
    for url in CANDIDATES:
        try:
            r = urllib.request.urlopen(url, timeout=30)
            data = r.read()
            print("OK", r.status, len(data), url)
            print("   ", data[:200])
        except Exception as e:
            print("ERR", type(e).__name__, str(e)[:60], url)


if __name__ == "__main__":
    main()
