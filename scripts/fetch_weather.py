"""Download daily Sydney temperatures (2022-2025) from the Open-Meteo historical weather API.

    python scripts/fetch_weather.py --out datasets/sydney-temperature-daily.csv

It asks for ERA5-Land, ECMWF's land-surface reanalysis on a 0.1 degree grid (via the Copernicus
Climate Change Service), at the cell over central Sydney; see datasets/README.md for attribution.
Sydney stands in for the state: about two thirds of NSW's population lives in Greater Sydney.
"""

from __future__ import annotations

import argparse
import csv
import json
import urllib.parse
import urllib.request
from pathlib import Path

URL = "https://archive-api.open-meteo.com/v1/archive"
SYDNEY = (-33.8678, 151.2073)
FIELDS = ("temperature_2m_mean", "temperature_2m_max", "temperature_2m_min")


def fetch(start: str, end: str) -> dict:
    query = urllib.parse.urlencode(
        {
            "latitude": SYDNEY[0],
            "longitude": SYDNEY[1],
            "start_date": start,
            "end_date": end,
            "daily": ",".join(FIELDS),
            "timezone": "Australia/Sydney",
            "models": "era5_land",
        }
    )
    with urllib.request.urlopen(f"{URL}?{query}", timeout=60) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("datasets/sydney-temperature-daily.csv"))
    parser.add_argument("--start", default="2022-01-01")
    parser.add_argument("--end", default="2025-12-31")
    args = parser.parse_args()

    daily = fetch(args.start, args.end)["daily"]
    rows = zip(daily["time"], *(daily[f] for f in FIELDS), strict=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["date", "tmean_c", "tmax_c", "tmin_c"])
        for day, *values in rows:
            if any(v is None for v in values):
                raise SystemExit(f"{day}: missing value in the API response")
            writer.writerow([day, *(f"{v:.1f}" for v in values)])
    print(f"wrote {len(daily['time'])} days to {args.out}")


if __name__ == "__main__":
    main()
