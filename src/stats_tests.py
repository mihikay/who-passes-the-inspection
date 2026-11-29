"""Statistical tests behind the headline claims.

Each test answers one plain question. Because we run several tests, we use a
Bonferroni-adjusted threshold (0.05 / number of tests) before calling anything significant.

Output: reports/stats_tests.csv and reports/logit_odds_ratios.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def two_group_rate_test(df: pd.DataFrame, group: pd.Series, label_a: str, label_b: str, question: str) -> dict:
    """Chi-square test of fail rate between two groups, plus the rate difference with a 95% CI."""
    a, b = df.loc[group, "failed"], df.loc[~group, "failed"]
    table = [[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]]
    chi2, p, _, _ = stats.chi2_contingency(table)
    pa, pb = a.mean(), b.mean()
    se = np.sqrt(pa * (1 - pa) / len(a) + pb * (1 - pb) / len(b))
    return {"question": question, "test": "chi-square",
            "group_a": f"{label_a} (n={len(a):,})", "rate_a": round(pa * 100, 1),
            "group_b": f"{label_b} (n={len(b):,})", "rate_b": round(pb * 100, 1),
            "difference_pts": round((pa - pb) * 100, 1),
            "ci95_low_pts": round((pa - pb - 1.96 * se) * 100, 1),
            "ci95_high_pts": round((pa - pb + 1.96 * se) * 100, 1),
            "statistic": round(chi2, 2), "p_value": p}


def main() -> None:
    df = pd.read_parquet(ROOT / "data" / "processed" / "model_table.parquet")
    hist = df[df["n_prior_inspections"] > 0].copy()          # rows that have a history to look at
    summer = df["month"].between(6, 10)
    tests = [
        two_group_rate_test(hist, hist["last_failed"] == 1, "failed last time", "did not fail last time",
                            "Are restaurants that failed last time more likely to fail again?"),
        two_group_rate_test(df, df["is_chain"] == 1, "chains", "independents",
                            "Do chains fail less than independent restaurants?"),
        two_group_rate_test(df, summer, "Jun-Oct", "Nov-May",
                            "Do inspections fail more in the warm months?"),
        two_group_rate_test(df, df["complaints_311_365d"] > 0, "1+ complaints in past year",
                            "no complaints", "Do 311 complaints point to restaurants that fail routine inspections?"),
    ]
    if "last_pests_observed" in hist:
        h = hist.dropna(subset=["last_pests_observed"])
        tests.append(two_group_rate_test(h, h["last_pests_observed"] == 1, "pests seen last time",
                                         "no pests seen last time",
                                         "Does seeing pests at the last visit predict failing the next one?"))

    # Mann-Whitney: are violation counts at the previous visit higher before a fail?
    f = hist.loc[hist.failed == 1, "last_n_violations"].dropna()
    p_ = hist.loc[hist.failed == 0, "last_n_violations"].dropna()
    u, pmw = stats.mannwhitneyu(f, p_, alternative="two-sided")
    tests.append({"question": "Do restaurants that fail have more violations at their previous visit?",
                  "test": "Mann-Whitney U", "group_a": f"before a fail (n={len(f):,})",
                  "rate_a": round(f.median(), 1), "group_b": f"before a pass (n={len(p_):,})",
                  "rate_b": round(p_.median(), 1), "difference_pts": round(f.mean() - p_.mean(), 2),
                  "statistic": round(u, 0), "p_value": pmw,
                  "note": "rate columns hold medians; difference is in mean violations"})

    res = pd.DataFrame(tests)
    alpha = 0.05 / len(res)
    res["significant_bonferroni"] = res["p_value"] < alpha
    res["p_value"] = res["p_value"].map(lambda x: f"{x:.2e}")
    REPORTS.mkdir(exist_ok=True)
    res.to_csv(REPORTS / "stats_tests.csv", index=False)
    print(f"Bonferroni threshold: {alpha:.4f}")
    print(res[["question", "rate_a", "rate_b", "difference_pts", "ci95_low_pts", "ci95_high_pts",
               "p_value", "significant_bonferroni"]].to_string(index=False))

    # Logistic regression: effect of each factor holding the others fixed.
    # Standard errors are clustered by restaurant because one place appears many times.
    m = hist.copy()
    m["summer"] = summer.loc[m.index].astype(int)
    m["any_311"] = (m["complaints_311_365d"] > 0).astype(int)
    m["risk_high"] = (m["risk_level"] == 1).astype(int)
    m["last_n_violations_c"] = m["last_n_violations"].clip(upper=15)
    m["yrs_since_last"] = m["days_since_last"].clip(upper=1500) / 365
    formula = ("failed ~ last_failed + last_n_violations_c + yrs_since_last + any_311 + is_chain + summer + risk_high"
               + (" + last_pests_observed + last_repeat_issue" if "last_pests_observed" in m else ""))
    cols = [c.strip() for c in formula.split("~")[1].split("+")] + ["failed", "license_no"]
    m = m.dropna(subset=cols)
    fit = smf.logit(formula, data=m).fit(disp=0, cov_type="cluster",
                                          cov_kwds={"groups": m["license_no"].astype(int)})
    ors = pd.DataFrame({"odds_ratio": np.exp(fit.params), "ci95_low": np.exp(fit.conf_int()[0]),
                        "ci95_high": np.exp(fit.conf_int()[1]), "p_value": fit.pvalues}).round(4)
    ors.to_csv(REPORTS / "logit_odds_ratios.csv")
    print(f"\nLogistic regression (n={int(fit.nobs):,}, clustered by restaurant):\n", ors.to_string())


if __name__ == "__main__":
    main()
