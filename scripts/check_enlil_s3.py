"""Найти имя S3-бакета в конфиге S3-Explorer."""

import re
import urllib.request


def main() -> None:
    url = "https://data.ngdc.noaa.gov/earth-science-services/models/space-weather/wsa-enlil/"
    html = urllib.request.urlopen(url, timeout=60).read().decode("utf-8", "ignore")
    # ищем s3exp_config / Bucket
    for pat in [r'Bucket\s*[:=]\s*["\']([^"\']+)', r's3exp_config\s*=\s*\{([^}]+)\}', r'"[a-z0-9.-]+\.s3[^"\']*"']:
        found = re.findall(pat, html)
        if found:
            print("PATTERN", pat, "->", found[:5])
    # последние 2500 символов (там обычно конфиг в конце)
    print("\n--- tail ---")
    print(html[-2500:])


if __name__ == "__main__":
    main()
