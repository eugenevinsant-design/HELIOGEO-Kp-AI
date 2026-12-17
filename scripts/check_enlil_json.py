"""Посмотреть формат WSA-Enlil time series и electron forecast."""

import json
import urllib.request

URLS = {
    "enlil": "https://services.swpc.noaa.gov/json/enlil_time_series.json",
    "electron": "https://services.swpc.noaa.gov/json/electron_fluence_forecast.json",
}


def main() -> None:
    for name, url in URLS.items():
        try:
            r = urllib.request.urlopen(url, timeout=40)
            data = json.loads(r.read())
            print(f"=== {name} ===")
            print("type:", type(data).__name__)
            if isinstance(data, list):
                print("n items:", len(data))
                print("first:", json.dumps(data[0], ensure_ascii=False)[:500])
                if len(data) > 1:
                    print("second:", json.dumps(data[1], ensure_ascii=False)[:300])
            elif isinstance(data, dict):
                print("keys:", list(data.keys())[:20])
        except Exception as e:
            print(name, "ERR", type(e).__name__, str(e)[:80])


if __name__ == "__main__":
    main()
