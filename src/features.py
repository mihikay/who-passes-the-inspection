"""Build the modeling table: one row per routine ("canvass") restaurant inspection.

Every feature uses only information available BEFORE the inspection day:
  * the restaurant's own inspection history (results, how many and how serious the violations were)
  * tags from the inspector's notes at the restaurant's PREVIOUS inspection
  * 311 complaints filed about the restaurant's address in the months before
  * basic facts: the city's risk level, whether it's part of a chain, month of year

Target: failed = 1 if the inspection result was "Fail".

Output: data/processed/model_table.parquet
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"

START = pd.Timestamp("2019-01-01")          # 311 complaint data is complete from 2019 on
GRADED = ["Pass", "Pass w/ Conditions", "Fail"]
NOTE_TAGS = ["pests_observed", "unsafe_temperature", "handwashing_problem", "food_discarded", "repeat_issue"]


def violation_summary(v: pd.DataFrame, insp: pd.DataFrame) -> pd.DataFrame:
    """Per inspection: number of violations, how many were marked priority, and whether
    the pest violation was cited.

    Chicago renumbered violations on 2018-07-01. Under the old code, 38 meant ventilation and
    pests were 18; "priority" labels did not exist yet. So the pest flag uses the right number
    for each era, and priority counts are left blank (NaN) for old-code inspections instead of 0.
    """
    new_code = v["inspection_id"].map(insp.set_index("inspection_id")["new_food_code"]).fillna(True).astype(bool)
    c = v["comment"].str.upper()
    v = v.assign(
        is_priority=c.str.contains(r"PRIORITY VIOLATION|PRIORITY\s*[\(\.,]?\s*7-38", regex=True)
        & ~c.str.contains("PRIORITY FOUNDATION"),
        is_pf=c.str.contains("PRIORITY FOUNDATION"),
        pest_code=v["violation_number"].eq(38) & new_code | v["violation_number"].eq(18) & ~new_code,
        new_code=new_code,
    )
    out = v.groupby("inspection_id").agg(
        n_violations=("violation_number", "size"),
        n_priority=("is_priority", "sum"),
        n_priority_foundation=("is_pf", "sum"),
        pest_code_cited=("pest_code", "max"),
        new_code=("new_code", "max"),
    ).reset_index()
    out.loc[~out["new_code"], ["n_priority", "n_priority_foundation"]] = np.nan
    return out.drop(columns="new_code")


def history_features(insp: pd.DataFrame, vsum: pd.DataFrame, note_tags: pd.DataFrame | None) -> pd.DataFrame:
    """Lagged features from each license's own earlier graded inspections."""
    # Re-inspections exist only to check that a failed place fixed things, so they almost
    # always "pass". Leaving them in would make "last result" mean "last re-inspection".
    h = insp[insp["results"].isin(GRADED) & insp["license_no"].fillna(0).gt(0)
             & ~insp["inspection_type_clean"].str.contains("re-insp|reinsp")].copy()
    h = h.merge(vsum, on="inspection_id", how="left")
    # no violation rows = zero violations; but keep priority counts blank for old-code inspections
    h["n_violations"] = h["n_violations"].fillna(0)
    pr = ["n_priority", "n_priority_foundation"]
    h[pr] = h[pr].astype(float)
    h.loc[h["new_food_code"], pr] = h.loc[h["new_food_code"], pr].fillna(0)
    h.loc[~h["new_food_code"], pr] = np.nan
    h["pest_code_cited"] = h["pest_code_cited"].fillna(False).astype(int)
    if note_tags is not None:
        h = h.merge(note_tags, on="inspection_id", how="left")
    h["is_fail"] = (h["results"] == "Fail").astype(int)
    h["is_pwc"] = (h["results"] == "Pass w/ Conditions").astype(int)
    h["is_complaint"] = h["inspection_type_clean"].str.contains("complaint|food poisoning").astype(int)
    h = h.sort_values(["license_no", "inspection_date", "inspection_id"])

    # Same-day records (e.g. a canvass and a complaint visit on one day) must not leak
    # into each other, so lag by calendar day, not by row.
    day = (h.groupby(["license_no", "inspection_date"])
             .agg(day_fail=("is_fail", "max"), day_pwc=("is_pwc", "max"),
                  day_n_viol=("n_violations", "max"), day_n_p=("n_priority", "max"),
                  day_n_pf=("n_priority_foundation", "max"), day_pest_code=("pest_code_cited", "max"),
                  day_complaint=("is_complaint", "max"), day_count=("inspection_id", "size"),
                  **({f"day_{t}": (t, "max") for t in NOTE_TAGS} if note_tags is not None else {}))
             .reset_index())
    g = day.groupby("license_no")
    day["first_seen"] = g["inspection_date"].transform("min")
    day["n_prior_inspections"] = g["day_count"].cumsum() - day["day_count"]
    day["n_prior_fails"] = g["day_fail"].cumsum() - day["day_fail"]
    day["prev_date"] = g["inspection_date"].shift(1)
    lag_cols = {"day_fail": "last_failed", "day_pwc": "last_pass_conditions", "day_n_viol": "last_n_violations",
                "day_n_p": "last_n_priority", "day_n_pf": "last_n_priority_foundation",
                "day_pest_code": "last_pest_code_cited"}
    if note_tags is not None:
        lag_cols |= {f"day_{t}": f"last_{t}" for t in NOTE_TAGS}
    for src, dst in lag_cols.items():
        day[dst] = g[src].shift(1)
    # complaint-driven inspections in the prior 365 days
    day["complaint_insp_365"] = 0
    for lic, idx in day.groupby("license_no").groups.items():
        d = day.loc[idx, "inspection_date"].values
        c = day.loc[idx, "day_complaint"].values
        cs = np.concatenate([[0], np.cumsum(c)])
        lo = np.searchsorted(d, d - np.timedelta64(365, "D"), side="left")
        hi = np.searchsorted(d, d, side="left")
        day.loc[idx, "complaint_insp_365"] = cs[hi] - cs[lo]
    day["last3_mean_violations"] = g["day_n_viol"].transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean())
    fail_date = day["inspection_date"].where(day["day_fail"] == 1)
    day["last_fail_date"] = fail_date.groupby(day["license_no"]).transform(lambda x: x.shift(1).ffill())
    day["days_since_last_fail"] = (day["inspection_date"] - day["last_fail_date"]).dt.days
    day["days_since_last"] = (day["inspection_date"] - day["prev_date"]).dt.days
    day["days_since_first_seen"] = (day["inspection_date"] - day["first_seen"]).dt.days
    day["prior_fail_rate"] = day["n_prior_fails"] / day["n_prior_inspections"].replace(0, np.nan)
    keep = ["license_no", "inspection_date", "n_prior_inspections", "n_prior_fails", "prior_fail_rate",
            "days_since_last", "days_since_first_seen", "complaint_insp_365", "last3_mean_violations",
            "days_since_last_fail"] + list(lag_cols.values())
    return day[keep]


def complaint_features(rows: pd.DataFrame, comp: pd.DataFrame) -> pd.DataFrame:
    """Count 311 restaurant complaints at the same address in the 90 and 365 days before."""
    comp = comp[~comp["is_duplicate"] & ~comp["is_canceled"] & comp["address_key"].ne("")]
    comp = comp.sort_values("created_date")
    by_addr = {k: v["created_date"].values for k, v in comp.groupby("address_key")}
    out90, out365 = [], []
    for key, dt in zip(rows["address_key"], rows["inspection_date"].values):
        d = by_addr.get(key)
        if d is None:
            out90.append(0); out365.append(0); continue
        hi = np.searchsorted(d, dt)                     # complaints filed before the inspection day
        out90.append(hi - np.searchsorted(d, dt - np.timedelta64(90, "D")))
        out365.append(hi - np.searchsorted(d, dt - np.timedelta64(365, "D")))
    return pd.DataFrame({"complaints_311_90d": out90, "complaints_311_365d": out365}, index=rows.index)


def area_fail_rate(rows: pd.DataFrame, insp: pd.DataFrame, window: int = 365, min_n: int = 20) -> np.ndarray:
    """Fail rate of routine inspections in the same ZIP code over the year BEFORE each inspection.

    Chicago assigns inspectors by area, so this partly captures how strict the local
    inspectors are, not only how clean the neighborhood's restaurants are.
    """
    r = insp[(insp["inspection_type_clean"] == "canvass") & insp["results"].isin(GRADED)
             & insp["zip"].ne("")].sort_values("inspection_date")
    r = r.assign(f=(r["results"] == "Fail").astype(int))
    grp = {k: (v["inspection_date"].values, np.concatenate([[0], v["f"].cumsum().values]))
           for k, v in r.groupby("zip")}
    out = np.full(len(rows), np.nan)
    for j, (z, dt) in enumerate(zip(rows["zip"].values, rows["inspection_date"].values)):
        g = grp.get(z)
        if g is None:
            continue
        dates, cs = g
        hi = np.searchsorted(dates, dt)
        lo = np.searchsorted(dates, dt - np.timedelta64(window, "D"))
        if hi - lo >= min_n:
            out[j] = (cs[hi] - cs[lo]) / (hi - lo)
    return out


def build(note_tags: pd.DataFrame | None = None) -> pd.DataFrame:
    insp = pd.read_parquet(INTERIM / "inspections.parquet")
    v = pd.read_parquet(INTERIM / "violations.parquet")
    comp = pd.read_parquet(INTERIM / "complaints.parquet")
    insp = insp[insp["facility_type_clean"] == "restaurant"]

    vsum = violation_summary(v, insp)
    hist = history_features(insp, vsum, note_tags)

    rows = insp[(insp["inspection_type_clean"] == "canvass")
                & insp["results"].isin(GRADED)
                & (insp["inspection_date"] >= START)
                & insp["license_no"].fillna(0).gt(0)].copy()
    rows = rows.drop_duplicates(["license_no", "inspection_date"])
    rows["failed"] = (rows["results"] == "Fail").astype(int)
    rows = rows.merge(hist, on=["license_no", "inspection_date"], how="left")
    rows = rows.join(complaint_features(rows, comp))
    rows["zip_fail_rate_365"] = area_fail_rate(rows, insp)

    chain_size = insp.groupby("dba_name")["license_no"].nunique()
    rows["chain_locations"] = rows["dba_name"].map(chain_size).fillna(1)
    rows["is_chain"] = (rows["chain_locations"] >= 5).astype(int)
    rows["month"] = rows["inspection_date"].dt.month
    rows["year"] = rows["inspection_date"].dt.year
    rows["first_inspection"] = rows["n_prior_inspections"].fillna(0).eq(0).astype(int)
    return rows


def main() -> None:
    tags_path = INTERIM / "note_tags_all.parquet"
    tags = pd.read_parquet(tags_path) if tags_path.exists() else None
    df = build(tags)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED / "model_table.parquet", index=False)
    print(f"routine inspections: {len(df):,}  restaurants: {df.license_no.nunique():,}  "
          f"failed: {df.failed.sum():,} ({df.failed.mean():.1%})  "
          f"{df.inspection_date.min():%Y-%m-%d} to {df.inspection_date.max():%Y-%m-%d}")
    print("note tags included" if tags is not None else "note tags not built yet (run src.distill first)")


if __name__ == "__main__":
    main()
