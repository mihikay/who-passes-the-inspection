"""Small, fast checks on the parts that are easiest to get subtly wrong:
parsing, address matching, and above all that no feature peeks at the future."""
import numpy as np
import pandas as pd

from src.features import area_fail_rate, complaint_features, history_features, violation_summary
from src.ingest import VIOL_RE, split_address, norm_street
from src.llm_tag import keyword_tags
from src.train import capture_at


def test_violation_regex_splits_number_title_comment():
    m = VIOL_RE.match("38. INSECTS, RODENTS, & ANIMALS NOT PRESENT - Comments: OBSERVED 20 MICE DROPPINGS")
    assert m.groups() == ("38", "INSECTS, RODENTS, & ANIMALS NOT PRESENT", "OBSERVED 20 MICE DROPPINGS")
    assert VIOL_RE.match("55. PHYSICAL FACILITIES INSTALLED").group(3) is None


def test_restaurant_and_311_addresses_normalize_to_same_key():
    assert split_address("1234 N. Clark St ") == norm_street("1234", "North", "CLARK STREET") == "1234 N CLARK"
    assert split_address("1200-1210 W MADISON AVE") == "1200 W MADISON"


def test_keyword_baseline_flags_pests():
    assert keyword_tags("38. Observed mouse droppings in storage")["pests_observed"]


def _insp(rows):
    df = pd.DataFrame(rows, columns=["inspection_id", "license_no", "inspection_date", "results", "inspection_type_clean"])
    df["inspection_date"] = pd.to_datetime(df["inspection_date"])
    df["new_food_code"] = df["inspection_date"] >= "2018-07-01"
    return df


def _vsum(ids, n):
    return pd.DataFrame({"inspection_id": ids, "n_violations": n, "n_priority": 0,
                         "n_priority_foundation": 0, "pest_code_cited": False})


def test_history_uses_only_earlier_days_and_skips_reinspections():
    insp = _insp([
        (1, 7, "2020-01-01", "Fail", "canvass"),
        (2, 7, "2020-01-08", "Pass", "canvass re-inspection"),   # must be ignored
        (3, 7, "2021-01-01", "Pass", "canvass"),
        (4, 7, "2021-01-01", "Fail", "complaint"),              # same day: must not leak into row 3
        (5, 7, "2022-01-01", "Pass", "canvass"),
    ])
    h = history_features(insp, _vsum([1, 2, 3, 4, 5], [9, 0, 2, 5, 1]), None).set_index("inspection_date")
    first, mid, last = h.loc["2020-01-01"], h.loc["2021-01-01"], h.loc["2022-01-01"]
    assert first["n_prior_inspections"] == 0 and np.isnan(first["last_failed"])
    assert mid["last_failed"] == 1 and mid["last_n_violations"] == 9      # from 2020, not the re-inspection
    assert mid["n_prior_fails"] == 1 and mid["days_since_last"] == 366
    assert last["last_failed"] == 1 and last["last_n_violations"] == 5    # same-day max, one day later
    assert last["complaint_insp_365"] == 1


def test_pest_flag_follows_food_code_renumbering():
    insp = _insp([(1, 7, "2017-05-01", "Fail", "canvass"), (2, 7, "2019-05-01", "Pass", "canvass")])
    v = pd.DataFrame({"inspection_id": [1, 1, 2], "violation_number": [38, 33, 38],
                      "comment": ["vent hood dirty", "x", "mouse droppings. PRIORITY VIOLATION 7-38-020"]})
    s = violation_summary(v, insp).set_index("inspection_id")
    assert not s.loc[1, "pest_code_cited"] and s.loc[2, "pest_code_cited"]   # old 38 = ventilation
    assert np.isnan(s.loc[1, "n_priority"]) and s.loc[2, "n_priority"] == 1


def test_311_complaints_counted_only_before_inspection_day():
    rows = pd.DataFrame({"address_key": ["1 N A", "1 N A"],
                         "inspection_date": pd.to_datetime(["2021-03-01", "2021-03-02"])})
    comp = pd.DataFrame({"address_key": ["1 N A"] * 3, "is_duplicate": [False, False, True],
                         "is_canceled": [False] * 3,
                         "created_date": pd.to_datetime(["2020-12-01", "2021-03-01", "2021-02-01"])})
    out = complaint_features(rows, comp)
    assert out["complaints_311_90d"].tolist() == [1, 1]       # day 2 gains the same-day complaint, loses Dec 1 (91 days back)
    assert out["complaints_311_365d"].tolist() == [1, 2]      # duplicate never counts


def test_area_fail_rate_uses_prior_year_only():
    dates = pd.date_range("2020-01-01", periods=30, freq="D")
    insp = pd.DataFrame({"inspection_date": dates, "zip": "60601", "inspection_type_clean": "canvass",
                         "results": ["Fail"] * 10 + ["Pass"] * 20})
    rows = pd.DataFrame({"zip": ["60601", "60601"], "inspection_date": [dates[25], dates[29] + pd.Timedelta(days=1)]})
    out = area_fail_rate(rows, insp, min_n=20)
    assert abs(out[0] - 10 / 25) < 1e-9
    assert abs(out[1] - 10 / 30) < 1e-9


def test_capture_at():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    s = np.arange(10)[::-1].astype(float)        # ranks rows 0..9 in order
    assert capture_at(y, s, 0.2) == 1 / 3
    assert capture_at(y, s, 1.0) == 1.0
