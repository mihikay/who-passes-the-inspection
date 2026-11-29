"""Three deeper questions, each checked against what chance alone would produce.

1. Are failures piled up in a few "bad" restaurants?
   Compare how many fails each restaurant had (2019-2024) with a simulation where every
   restaurant has the same fail chance. Anything beyond the simulation is real persistence.
2. Is the neighborhood effect about the restaurant or the place?
   Chain locations follow the same playbook everywhere. If a Subway fails more often in ZIP
   codes where independent restaurants fail a lot, the gap comes from the place (inspectors,
   building stock, pests), not from how the restaurant is run. Tested with brand fixed effects.
3. What happens after a fail?
   How fast the city returns, how many pass, and whether the same problem is back next year.
4. Same findings, same grade? Holding fixed exactly which violations were cited, does the
   ZIP code still change the chance of a fail?
5. Do 311 complaints get their own inspections? And does the risk model over-target some areas?
Plus a scheduling comparison: how often low-risk visits find a fail vs visits to pest-cited kitchens.

Usage: python -m src.deep_dive      (after src.features and src.train)
Outputs: reports/deep_dive.json, reports/figures/{repeat_fails_vs_chance,chains_by_zip}.png,
         dashboard/zip_chain_vs_independent.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
INTERIM, REPORTS, FIGS, DASH = (ROOT / "data" / "interim", ROOT / "reports",
                                ROOT / "reports" / "figures", ROOT / "dashboard")
GRADED = ["Pass", "Pass w/ Conditions", "Fail"]
BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False})
SEED = 7


def repeat_offenders(df: pd.DataFrame) -> dict:
    d = df[df.year <= 2024]
    g = d.groupby("license_no").agg(n=("failed", "size"), f=("failed", "sum"))
    h = g[g.n >= 5]                                   # enough visits to tell luck from habit
    p = h.f.sum() / h.n.sum()
    rng = np.random.default_rng(SEED)
    sims = np.array([np.bincount(rng.binomial(h.n.values, p), minlength=13)[:7] for _ in range(2000)])
    obs = np.bincount(h.f.values, minlength=13)[:7]
    chronic_obs, chronic_sim = obs[4:].sum(), sims[:, 4:].sum(1)
    never_obs, never_sim = obs[0], sims[:, 0]
    # correlation between two inspections of the same restaurant (beta-binomial moment estimate)
    n, y, P = g.n.values, g.f.values, g.f.sum() / g.n.sum()
    icc = ((y - n * P) ** 2 - n * P * (1 - P)).sum() / (P * (1 - P) * (n * (n - 1)).sum())

    fig, ax = plt.subplots(figsize=(7, 3.9))
    x = np.arange(7)
    ax.bar(x - 0.2, obs, 0.38, color=BLUE, label="Actual restaurants")
    ax.bar(x + 0.2, sims.mean(0), 0.38, color=GRAY, label="If every restaurant had the same odds")
    ax.set_xticks(x, [str(k) for k in x])
    ax.set_xlabel(f"Failed routine inspections, 2019-2024 (restaurants inspected 5+ times, n={len(h):,})")
    ax.set_ylabel("Restaurants")
    ax.set_title("More always-clean and more chronic failers than luck would give", loc="left")
    ax.legend(frameon=False); ax.grid(axis="y", color="#eeeeee"); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(FIGS / "repeat_fails_vs_chance.png", dpi=150, facecolor="white"); plt.close(fig)

    return {"restaurants_5plus": int(len(h)), "fail_rate_5plus": round(p, 3),
            "never_failed_actual": int(never_obs), "never_failed_chance": round(float(never_sim.mean()), 1),
            "never_failed_chance_95": [int(np.percentile(never_sim, 2.5)), int(np.percentile(never_sim, 97.5))],
            "failed_4plus_actual": int(chronic_obs), "failed_4plus_chance": round(float(chronic_sim.mean()), 1),
            "failed_4plus_chance_95": [int(np.percentile(chronic_sim, 2.5)), int(np.percentile(chronic_sim, 97.5))],
            "share_of_fails_from_4plus": round(float(h.loc[h.f >= 4, "f"].sum() / h.f.sum()), 3),
            "same_restaurant_correlation": round(float(icc), 3)}


def place_vs_restaurant(df: pd.DataFrame) -> dict:
    df = df[df.zip.str.len() == 5]
    ind = df[df.is_chain == 0].groupby("zip").failed.agg(["mean", "size"])
    ind = ind[ind["size"] >= 100]["mean"].rename("zip_indep_rate")
    c = df[df.is_chain == 1].join(ind, on="zip").dropna(subset=["zip_indep_rate"]).copy()
    c["brand"] = c.dba_name.str.upper().str.replace(r"[^A-Z ]", "", regex=True).str.strip()
    c = c[c.groupby("brand").brand.transform("size") >= 20]
    m = smf.ols("failed ~ zip_indep_rate + C(brand) + C(year) + C(month)", data=c).fit(
        cov_type="cluster", cov_kwds={"groups": c.license_no.astype(int)})
    lo, hi = ind.quantile(1 / 3), ind.quantile(2 / 3)
    c["zip_group"] = np.select([c.zip_indep_rate <= lo, c.zip_indep_rate >= hi], ["low", "high"], "middle")
    by = c.groupby("zip_group").failed.agg(["mean", "size"])
    sub = c[c.brand == "SUBWAY"].groupby("zip_group").failed.agg(["mean", "size"])

    zc = df.groupby(["zip", "is_chain"]).failed.agg(["mean", "size"]).unstack()
    zc.columns = ["indep_fail_rate", "chain_fail_rate", "indep_inspections", "chain_inspections"]
    zc = zc.dropna()
    zc[["indep_fail_rate", "chain_fail_rate"]] = (zc[["indep_fail_rate", "chain_fail_rate"]] * 100).round(1)
    zc.reset_index().to_csv(DASH / "zip_chain_vs_independent.csv", index=False)
    big = zc[(zc.indep_inspections >= 100) & (zc.chain_inspections >= 30)]

    order = ["low", "middle", "high"]
    fig, ax = plt.subplots(figsize=(7, 3.9))
    xs = np.arange(3)
    ax.bar(xs - 0.2, [by.loc[k, "mean"] * 100 for k in order], 0.38, color=BLUE, label="All chain locations")
    ax.bar(xs + 0.2, [sub.loc[k, "mean"] * 100 for k in order], 0.38, color=ORANGE, label="Subway only")
    for j, k in enumerate(order):
        for off, val in ((-0.2, by.loc[k, "mean"]), (0.2, sub.loc[k, "mean"])):
            ax.annotate(f"{val:.0%}", (j + off, val * 100), ha="center", va="bottom", xytext=(0, 3),
                        textcoords="offset points", fontsize=9, color=INK)
    ax.set_xticks(xs, ["Lowest third", "Middle third", "Highest third"])
    ax.set_xlabel("ZIP codes, grouped by how often their independent restaurants fail")
    ax.set_ylabel("Chain inspections failed (%)")
    ax.set_title("The same chains fail more often in some parts of the city", loc="left")
    ax.legend(frameon=False, loc="upper left"); ax.grid(axis="y", color="#eeeeee"); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(FIGS / "chains_by_zip.png", dpi=150, facecolor="white"); plt.close(fig)

    return {"zips_compared": int(len(big)),
            "zip_corr_chain_vs_indep": round(float(np.corrcoef(big.indep_fail_rate, big.chain_fail_rate)[0, 1]), 3),
            "brand_fe_slope": round(float(m.params["zip_indep_rate"]), 3),
            "brand_fe_ci95": [round(float(v), 3) for v in m.conf_int().loc["zip_indep_rate"]],
            "brand_fe_p": float(m.pvalues["zip_indep_rate"]), "chain_inspections": int(len(c)),
            "brands": int(c.brand.nunique()),
            "chain_fail_rate_by_zip_group": {k: round(float(by.loc[k, "mean"]), 3) for k in order},
            "subway_fail_rate_by_zip_group": {k: round(float(sub.loc[k, "mean"]), 3) for k in order},
            "subway_n_by_zip_group": {k: int(sub.loc[k, "size"]) for k in order}}


def after_a_fail() -> dict:
    i = pd.read_parquet(INTERIM / "inspections.parquet")
    v = pd.read_parquet(INTERIM / "violations.parquet")
    i = i[(i.facility_type_clean == "restaurant") & i.license_no.fillna(0).gt(0)]
    i = i.sort_values(["license_no", "inspection_date", "inspection_id"])
    nxt = i.groupby("license_no")[["inspection_date", "results", "inspection_type_clean"]].shift(-1)
    fails = i[(i.inspection_type_clean == "canvass") & (i.results == "Fail")
              & i.inspection_date.between("2019-01-01", "2026-08-01")]      # leave time for a follow-up
    n = nxt.loc[fails.index]
    days = (n.inspection_date - fails.inspection_date).dt.days

    # Does the same problem come back at the NEXT ROUTINE visit? (new food code only)
    r = i[(i.inspection_type_clean == "canvass") & i.results.isin(GRADED) & (i.inspection_date >= "2018-07-01")]
    r = r.drop_duplicates(["license_no", "inspection_date"]).copy()
    r["next_id"] = r.groupby("license_no").inspection_id.shift(-1)
    r["gap"] = (r.groupby("license_no").inspection_date.shift(-1) - r.inspection_date).dt.days
    r = r.dropna(subset=["next_id"])
    pest_ids = set(v.loc[v.violation_number == 38, "inspection_id"])
    had = r.inspection_id.isin(pest_ids)
    again = r.next_id.astype(int).isin(pest_ids)
    return {"routine_fails": int(len(fails)),
            "followup_within_30d": round(float((days <= 30).mean()), 3),
            "next_visit_passed": round(float(n.results.isin(["Pass", "Pass w/ Conditions"]).mean()), 3),
            "pests_cited": int(had.sum()),
            "pests_again_next_routine": round(float(again[had].mean()), 3),
            "pests_next_routine_if_not_cited": round(float(again[~had].mean()), 3),
            "median_days_to_next_routine_after_pests": int(r.loc[had, "gap"].median())}


def schedule_scenario(df: pd.DataFrame) -> dict:
    t = pd.read_csv(DASH / "risk_scores_test.csv", parse_dates=["inspection_date"])
    te = df[df.year >= 2025]
    pest = te.last_pest_code_cited == 1
    low = t.risk_decile <= 2
    years = (t.inspection_date.max() - t.inspection_date.min()).days / 365.25
    return {"test_visits": int(len(t)), "low_risk_visits": int(low.sum()),
            "low_risk_visits_per_year": int(round(low.sum() / years)),
            "low_risk_fail_rate": round(float(t.loc[low, "failed"].mean()), 3),
            "overall_fail_rate": round(float(t.failed.mean()), 3),
            "share_of_fails_in_low_risk": round(float(t.loc[low, "failed"].sum() / t.failed.sum()), 3),
            "pest_cited_last_time_visits": int(pest.sum()),
            "pest_cited_last_time_fail_rate": round(float(te.loc[pest, "failed"].mean()), 3)}


def grading_consistency(df: pd.DataFrame) -> dict:
    """Same findings, same grade? Hold fixed exactly which violations were cited at the
    inspection itself, then test whether the ZIP code still changes the chance of a fail."""
    from scipy import stats
    import statsmodels.api as sm
    from src.features import violation_summary
    insp = pd.read_parquet(INTERIM / "inspections.parquet", columns=["inspection_id", "new_food_code"])
    v = pd.read_parquet(INTERIM / "violations.parquet")
    d = df[df.zip.str.len() == 5].merge(violation_summary(v, insp), on="inspection_id", how="left")
    d = d[d.zip.isin(d.zip.value_counts().loc[lambda s: s >= 100].index)].reset_index(drop=True)
    d["n_p"] = d.n_priority.fillna(0).clip(upper=5)
    d["n_pf"] = d.n_priority_foundation.fillna(0).clip(upper=6)
    vv = v[v.inspection_id.isin(d.inspection_id)]
    X = pd.crosstab(vv.inspection_id, vv.violation_number).clip(upper=1)
    X = X.loc[:, X.sum() >= 50]
    X.columns = [f"v{c}" for c in X.columns]
    A = d[["inspection_id", "zip", "failed", "n_p", "n_pf"]].join(X, on="inspection_id").fillna(0)
    base = sm.add_constant(A[list(X.columns) + ["n_p", "n_pf"]].astype(float))
    Z = pd.get_dummies(A.zip, prefix="z", drop_first=True).astype(float)
    m1 = sm.Logit(A.failed, base).fit(disp=0, maxiter=300)
    m2 = sm.Logit(A.failed, pd.concat([base, Z], axis=1)).fit(disp=0, maxiter=300)
    lr = 2 * (m2.llf - m1.llf)
    zc = pd.concat([m2.params[Z.columns], pd.Series({"ref": 0.0})])
    lo, hi = zc.quantile(0.1), zc.quantile(0.9)
    core = base.values @ m2.params[base.columns].values
    p_lo, p_hi = 1 / (1 + np.exp(-(core + lo))), 1 / (1 + np.exp(-(core + hi)))
    return {"inspections": int(len(A)), "zips": int(A.zip.nunique()), "violation_types_controlled": int(X.shape[1]),
            "lr_stat": round(float(lr), 1), "df": int(Z.shape[1]), "p_value": float(stats.chi2.sf(lr, Z.shape[1])),
            "odds_ratio_90th_vs_10th_zip": round(float(np.exp(hi - lo)), 2),
            "avg_fail_chance_if_graded_like_10th_pct_zip": round(float(p_lo.mean()), 3),
            "avg_fail_chance_if_graded_like_90th_pct_zip": round(float(p_hi.mean()), 3)}


def complaints_followup() -> dict:
    """Do 311 complaints get their own inspection? (explains why they don't predict routine fails)"""
    c = pd.read_parquet(INTERIM / "complaints.parquet")
    c = c[~c.is_duplicate & ~c.is_canceled & c.address_key.ne("")]
    i = pd.read_parquet(INTERIM / "inspections.parquet")
    r = i[i.facility_type_clean == "restaurant"]
    ci = r[r.inspection_type_clean.str.contains("complaint") & ~r.inspection_type_clean.str.contains("re-insp")]
    c = c[c.address_key.isin(set(r.address_key)) & c.created_date.between("2019-01-01", "2026-09-01")]
    by = {k: np.sort(g.inspection_date.values) for k, g in ci.groupby("address_key")}
    hit = []
    for k, dt in zip(c.address_key, c.created_date.values.astype("datetime64[ns]")):
        a = by.get(k)
        j = np.searchsorted(a, dt) if a is not None else 0
        hit.append(a is not None and j < len(a) and a[j] - dt <= np.timedelta64(60, "D"))
    graded = ci[(ci.inspection_date >= "2019-01-01") & ci.results.isin(GRADED)]
    return {"complaints_at_restaurant_addresses": int(len(c)),
            "followed_by_complaint_inspection_60d": round(float(np.mean(hit)), 3),
            "complaint_inspection_fail_rate": round(float(graded.results.eq("Fail").mean()), 3),
            "complaint_inspections": int(len(graded))}


def where_the_model_sends_inspectors(df: pd.DataFrame) -> dict:
    """Does ranking by risk pile visits into high-fail areas beyond their share of fails?"""
    from src.train import AREA, COMPLAINTS, CONTEXT, HISTORY, NOTE_TAGS, capture_at, fit_lgb
    feats = HISTORY + COMPLAINTS + CONTEXT + AREA + [t for t in NOTE_TAGS if t in df]
    df = df.copy(); df[feats] = df[feats].astype(float)
    tr, va, te = df[df.year <= 2023], df[df.year == 2024], df[df.year >= 2025].copy()
    pre = df[df.year <= 2024].groupby("zip").failed.agg(["mean", "size"])
    pre = pre[pre["size"] >= 100]["mean"]
    lo, hi = pre.quantile(1 / 3), pre.quantile(2 / 3)
    te["zr"] = te.zip.map(pre)
    te = te.dropna(subset=["zr"])
    te["tier"] = np.select([te.zr <= lo, te.zr >= hi], ["low", "high"], "middle")
    out = {"share_of_visits": te.tier.value_counts(normalize=True).round(3).to_dict(),
           "share_of_fails": te[te.failed == 1].tier.value_counts(normalize=True).round(3).to_dict()}
    for name, fs in (("with_area", feats), ("without_area", [f for f in feats if f not in AREA])):
        m = fit_lgb(tr[fs], tr.failed, va[fs], va.failed)
        s = m.predict(te[fs], num_iteration=m.best_iteration)
        top = te.iloc[np.argsort(-s)[: int(len(te) * 0.2)]]
        out[name] = {"share_of_top20_visits": top.tier.value_counts(normalize=True).round(3).to_dict(),
                     "fail_rate_of_flagged": top.groupby("tier").failed.mean().round(3).to_dict(),
                     "fails_found_top20": round(float(capture_at(te.failed.values, s, 0.2)), 3)}
    return out


def chain_leakage_check(df: pd.DataFrame) -> dict:
    """The chain flag counts locations over the whole dataset. Recount using only locations
    seen before each inspection, retrain, and compare."""
    from sklearn.metrics import roc_auc_score
    from src.train import AREA, COMPLAINTS, CONTEXT, HISTORY, NOTE_TAGS, capture_at, fit_lgb
    insp = pd.read_parquet(INTERIM / "inspections.parquet")
    insp = insp[insp.facility_type_clean == "restaurant"].dropna(subset=["license_no"])
    first = insp.groupby(["dba_name", "license_no"]).inspection_date.min().reset_index()
    by = {k: np.sort(g.inspection_date.values) for k, g in first.groupby("dba_name")}
    prior = [max(1, int(np.searchsorted(by[n], dt))) if n in by else 1
             for n, dt in zip(df.dba_name, df.inspection_date.values)]
    feats = HISTORY + COMPLAINTS + CONTEXT + AREA + [t for t in NOTE_TAGS if t in df]
    out = {"rows_where_flag_changes": round(float(((np.array(prior) >= 5).astype(int) != df.is_chain).mean()), 4)}
    alt = df.assign(chain_locations=prior, is_chain=(np.array(prior) >= 5).astype(int))
    for name, d in (("original", df), ("prior_only", alt)):
        d = d.copy(); d[feats] = d[feats].astype(float)
        tr, va, te = d[d.year <= 2023], d[d.year == 2024], d[d.year >= 2025]
        m = fit_lgb(tr[feats], tr.failed, va[feats], va.failed)
        sc = m.predict(te[feats], num_iteration=m.best_iteration)
        out[name] = {"auc": round(float(roc_auc_score(te.failed, sc)), 3),
                     "fails_found_top20": round(float(capture_at(te.failed.values, sc, 0.2)), 3)}
    return out


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(ROOT / "data" / "processed" / "model_table.parquet")
    out = {"repeat_offenders": repeat_offenders(df), "place_vs_restaurant": place_vs_restaurant(df),
           "after_a_fail": after_a_fail(), "schedule_scenario": schedule_scenario(df),
           "grading_consistency": grading_consistency(df), "complaints_followup": complaints_followup(),
           "where_the_model_sends_inspectors": where_the_model_sends_inspectors(df),
           "chain_leakage_check": chain_leakage_check(df)}
    (REPORTS / "deep_dive.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
