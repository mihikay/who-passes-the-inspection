"""Download the raw data from the City of Chicago open data portal (no login needed).

  Food Inspections            https://data.cityofchicago.org/d/4ijn-s7e5
  311 Service Requests        https://data.cityofchicago.org/d/v6vf-nfxy  (type "Restaurant Complaint")

Both are published under the City's open data terms. 311 complaints are pulled one
year at a time through the Socrata API, because one big request times out.

Usage: python -m src.download [--start-year 2018]
"""
from __future__ import annotations

import argparse
import datetime as dt
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BASE = "https://data.cityofchicago.org"
HEADERS = {"User-Agent": "chicago-restaurant-inspections (portfolio project)"}


def fetch(url: str, dest: Path, tries: int = 4) -> int:
    for attempt in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=900) as r, open(dest, "wb") as f:
                n = 0
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    n += len(chunk)
            return n
        except Exception as e:  # network hiccups are common on big downloads
            if attempt == tries:
                raise
            wait = 10 * attempt
            print(f"  retry {attempt} after error: {e} (waiting {wait}s)")
            time.sleep(wait)
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Download Chicago food inspections and 311 restaurant complaints.")
    ap.add_argument("--start-year", type=int, default=2018)
    ap.add_argument("--skip-inspections", action="store_true")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)

    if not args.skip_inspections:
        n = fetch(f"{BASE}/api/views/4ijn-s7e5/rows.csv?accessType=DOWNLOAD", RAW / "food_inspections.csv")
        print(f"food_inspections.csv  {n / 1e6:.0f} MB")

    for year in range(args.start_year, dt.date.today().year + 1):
        where = f"created_date between '{year}-01-01T00:00:00' and '{year}-12-31T23:59:59'"
        q = urllib.parse.urlencode({"sr_type": "Restaurant Complaint", "$limit": 100000, "$where": where})
        n = fetch(f"{BASE}/resource/v6vf-nfxy.csv?{q}", RAW / f"c311_{year}.csv")
        print(f"c311_{year}.csv  {n / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
