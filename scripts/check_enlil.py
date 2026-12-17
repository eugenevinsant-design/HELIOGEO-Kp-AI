"""Проверить листинг NCEI WSA-Enlil и скачать один файл."""

import re
import urllib.request

BASE = "https://data.ngdc.noaa.gov/earth-science-services/models/space-weather/wsa-enlil/"


def main() -> None:
    url = BASE + "2024/05/"
    html = urllib.request.urlopen(url, timeout=60).read().decode("utf-8", "ignore")
    print("listing len:", len(html))
    files = re.findall(r'href="([^"]+)"', html)
    print("hrefs:", len(files))
    for f in files[:30]:
        print("  ", f)


if __name__ == "__main__":
    main()
