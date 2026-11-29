"""Clean the raw Chicago downloads into tidy tables.

Inputs  (data/raw/, see `python -m src.download`):
  food_inspections.csv        City of Chicago "Food Inspections" (4ijn-s7e5)
  c311_<year>.csv             311 service requests of type "Restaurant Complaint" (v6vf-nfxy)

Outputs (data/interim/):
  inspections.parquet   one row per inspection
  violations.parquet    one row per violation cited (number, title, inspector comment)
  complaints.parquet    one row per 311 restaurant complaint (duplicates removed)
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"

# Chicago switched to a new food code on 2018-07-01 and renumbered violations.
NEW_CODE_DATE = pd.Timestamp("2018-07-01")

VIOL_RE = re.compile(r"^\s*(\d+)\.\s*(.*?)(?:\s*-\s*Comments:\s*(.*))?$", re.S)


def norm_street(num, direction, name) -> str:
    """'1234', 'N', 'CLARK ST' -> '1234 N CLARK'. Used to join 311 complaints to restaurants."""
    num = str(num or "").strip().split("-")[0]
    direction = str(direction or "").strip().upper()[:1]
    name = re.sub(r"[^A-Z0-9 ]", " ", str(name or "").upper())
    name = re.sub(r"\b(ST|AVE|AV|BLVD|RD|DR|PL|CT|PKWY|HWY|LN|TER|WAY|STREET|AVENUE|ROAD|DRIVE)\b", " ", name)
    name = re.sub(r"\s+", " ", name).strip()
    return f"{num} {direction} {name}".replace("  ", " ").strip()


def split_address(addr: str) -> str:
    """Restaurant address '1234 N CLARK ST ' -> normalized key."""
    a = re.sub(r"\s+", " ", str(addr or "").upper()).strip()
    m = re.match(r"^(\d+)(?:-\d+)?\s+([NSEW])\.?\s+(.*)$", a)
    if not m:
        m2 = re.match(r"^(\d+)(?:-\d+)?\s+(.*)$", a)
        return norm_street(m2.group(1), "", m2.group(2)) if m2 else ""
    return norm_street(m.group(1), m.group(2), m.group(3))


def load_inspections() -> pd.DataFrame:
    d = pd.read_csv(RAW / "food_inspections.csv", dtype=str)
    d.columns = ["inspection_id", "dba_name", "aka_name", "license_no", "facility_type", "risk",
                 "address", "city", "state", "zip", "inspection_date", "inspection_type",
                 "results", "violations", "latitude", "longitude", "location"]
    d = d.drop(columns=["location"])
    d["inspection_id"] = pd.to_numeric(d["inspection_id"])
    d["license_no"] = pd.to_numeric(d["license_no"], errors="coerce").astype("Int64")
    d["inspection_date"] = pd.to_datetime(d["inspection_date"], format="%m/%d/%Y")
    for c in ["latitude", "longitude"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in ["dba_name", "aka_name", "facility_type", "risk", "address", "city", "inspection_type", "results"]:
        d[c] = d[c].fillna("").str.strip()
    d["zip"] = d["zip"].fillna("").str[:5]
    d["facility_type_clean"] = d["facility_type"].str.lower()
    d["inspection_type_clean"] = d["inspection_type"].str.lower().str.replace(r"\s+", " ", regex=True)
    d["risk_level"] = d["risk"].str.extract(r"Risk (\d)")[0].astype("Int64")
    d["address_key"] = d["address"].map(split_address)
    d["new_food_code"] = d["inspection_date"] >= NEW_CODE_DATE
    d = d.drop_duplicates("inspection_id")
    return d


def explode_violations(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for iid, text in zip(d["inspection_id"], d["violations"]):
        if not isinstance(text, str) or not text.strip():
            continue
        for part in text.split(" | "):
            m = VIOL_RE.match(part)
            if not m:
                continue
            num, title, comment = m.groups()
            rows.append((iid, int(num), title.strip(), (comment or "").strip()))
    v = pd.DataFrame(rows, columns=["inspection_id", "violation_number", "violation_title", "comment"])
    return v


def load_complaints() -> pd.DataFrame:
    files = sorted(RAW.glob("c311_*.csv"))
    c = pd.concat([pd.read_csv(f, dtype=str) for f in files], ignore_index=True)
    c = c.drop_duplicates("sr_number")
    c["created_date"] = pd.to_datetime(c["created_date"])
    c["is_duplicate"] = c["duplicate"].str.lower().eq("true")
    c["is_canceled"] = c["status"].str.lower().eq("canceled")
    c["address_key"] = [norm_street(n, d_, s) for n, d_, s in
                        zip(c["street_number"], c["street_direction"], c["street_name"])]
    c["zip"] = c["zip_code"].fillna("").str[:5]
    keep = ["sr_number", "status", "origin", "created_date", "street_address", "zip", "address_key",
            "community_area", "ward", "latitude", "longitude", "is_duplicate", "is_canceled",
            "parent_sr_number"]
    return c[keep]


def main() -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    d = load_inspections()
    v = explode_violations(d)
    d.drop(columns=["violations"]).to_parquet(INTERIM / "inspections.parquet", index=False)
    v.to_parquet(INTERIM / "violations.parquet", index=False)
    print(f"inspections: {len(d):,}  ({d.inspection_date.min():%Y-%m-%d} to {d.inspection_date.max():%Y-%m-%d})")
    print(f"violations parsed: {len(v):,}  from {v.inspection_id.nunique():,} inspections")
    if list(RAW.glob("c311_*.csv")):
        c = load_complaints()
        c.to_parquet(INTERIM / "complaints.parquet", index=False)
        print(f"311 restaurant complaints: {len(c):,}  "
              f"(duplicates flagged: {c.is_duplicate.sum():,}, canceled: {c.is_canceled.sum():,})")


if __name__ == "__main__":
    main()
