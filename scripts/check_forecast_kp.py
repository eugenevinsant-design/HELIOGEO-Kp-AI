"""Проверка гибридного прогноза на моментах вокруг бури G5."""

import json

from swxlib.forecast_kp import forecast_kp


def main() -> None:
    for when in ("2024-05-10T00:00", "2024-05-10T18:00"):
        print(f"\n=== {when} ===")
        result = forecast_kp(when)
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
