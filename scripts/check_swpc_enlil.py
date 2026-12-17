"""Поиск машиночитаемых WSA-Enlil данных на SWPC."""

import urllib.request

CANDIDATES = [
    # вероятные JSON/текст эндпоинты WSA-Enlil
    "https://services.swpc.noaa.gov/products/wsa-enlil/earth.json",
    "https://services.swpc.noaa.gov/products/ccmc/wsa_enlil.json",
    "https://services.swpc.noaa.gov/json/wsa_enlil.json",
    "https://services.swpc.noaa.gov/text/wsa-enlil.txt",
    # архив
    "https://www.swpc.noaa.gov/products/archived-space-weather-products",
    "https://services.swpc.noaa.gov/products/noaa-scales.json",
    # прогноз SW (иногда тут)
    "https://services.swpc.noaa.gov/text/3-day-forecast.txt",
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
