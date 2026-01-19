"""Download the raw datasets used in this case study.

This script is optional.
The repo already includes small raw CSVs in data/raw/ for convenience.

Run:
    python -m src.download_data

"""

from __future__ import annotations

from pathlib import Path

import requests


UBER_JAN_FEB_FOIL_URL = (
    "https://raw.githubusercontent.com/fivethirtyeight/uber-tlc-foil-response/master/Uber-Jan-Feb-FOIL.csv"
)

TAXI_ZONE_LOOKUP_URL = (
    "https://raw.githubusercontent.com/fivethirtyeight/uber-tlc-foil-response/master/uber-trip-data/taxi-zone-lookup.csv"
)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _download(url: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    resp = requests.get(url, timeout=60)
    resp.raise_for_status()

    out_path.write_bytes(resp.content)
    print(f"Downloaded: {out_path}")


def main() -> None:
    root = _project_root()

    raw_dir = root / "data" / "raw"
    _download(UBER_JAN_FEB_FOIL_URL, raw_dir / "uber_jan_feb_2015.csv")
    _download(TAXI_ZONE_LOOKUP_URL, raw_dir / "taxi_zone_lookup.csv")


if __name__ == "__main__":
    main()
