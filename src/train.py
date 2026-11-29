"""Train and test the "which restaurant should we inspect first?" model.

Split by time, the way it would be used for real:
  train       2019-2023
  validation  2024       (used to pick settings and the number of trees)
  test        2025-2026  (touched once, at the end)

Models compared on the test years:
  random order          what inspectors get with no ranking at all
  simple rule           sort by number of violations at the last visit
  logistic regression   all features, linear
  LightGBM              all features, gradient boosted trees
  LightGBM ablations    without 311 complaints, without note tags

The business metric: if inspectors visit the riskiest 20% first, what share of all
failures do they find? (Random order finds 20% by definition.)

Outputs: reports/model_results.csv, reports/figures/*.png, dashboard/risk_scores_test.csv,
         models/lightgbm.txt
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
REPORTS, FIGS = ROOT / "reports", ROOT / "reports" / "figures"
SEED = 42

HISTORY = ["n_prior_inspections", "n_prior_fails", "prior_fail_rate", "days_since_last", "days_since_first_seen",
           "complaint_insp_365", "last_failed", "last_pass_conditions", "last_n_violations", "last_n_priority",
           "last_n_priority_foundation", "last_pest_code_cited", "first_inspection", "last3_mean_violations",
           "days_since_last_fail"]
COMPLAINTS = ["complaints_311_90d", "complaints_311_365d"]
CONTEXT = ["risk_level", "is_chain", "chain_locations", "month"]
AREA = ["zip_fail_rate_365"]
NOTE_TAGS = ["last_pests_observed", "last_unsafe_temperature", "last_handwashing_problem",
             "last_food_discarded", "last_repeat_issue"]


def capture_at(y: np.ndarray, score: np.ndarray, frac: float) -> float:
    """Share of all failures found when visiting the top `frac` of restaurants by score."""
    k = int(round(len(y) * frac))
    order = np.argsort(-score, kind="stable")
    return y[order[:k]].sum() / y.sum()


def evaluate(name: str, y: np.ndarray, score: np.ndarray) -> dict:
    return {"model": name, "roc_auc": roc_auc_score(y, score), "pr_auc": average_precision_score(y, score),
            "fails_found_top10pct": capture_at(y, score, 0.10), "fails_found_top20pct": capture_at(y, score, 0.20),
            "fails_found_top30pct": capture_at(y, score, 0.30)}


def fit_lgb(Xtr, ytr, Xva, yva):
    # Small trees + strong regularization: picked on the 2024 validation year.
    params = dict(objective="binary", learning_rate=0.02, num_leaves=7, min_child_samples=300,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
                  seed=SEED, verbose=-1, deterministic=True, force_row_wise=True)
    dtr, dva = lgb.Dataset(Xtr, ytr), lgb.Dataset(Xva, yva)
    model = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(150, verbose=False)])
    return model


def main() -> None:
    df = pd.read_parquet(ROOT / "data" / "processed" / "model_table.parquet")
    have_tags = all(c in df for c in NOTE_TAGS)
    feats_all = HISTORY + COMPLAINTS + CONTEXT + AREA + (NOTE_TAGS if have_tags else [])
    df[feats_all] = df[feats_all].astype(float)

    tr = df[df.year <= 2023]
    va = df[df.year == 2024]
    te = df[df.year >= 2025]
    print(f"train {len(tr):,} ({tr.failed.mean():.1%} fail)  val {len(va):,}  test {len(te):,} ({te.failed.mean():.1%})")
    yte = te["failed"].values
    results = []

    rng = np.random.default_rng(SEED)
    results.append(evaluate("random order", yte, rng.random(len(te))))
    results.append(evaluate("simple rule: most violations last visit", yte,
                            te["last_n_violations"].fillna(0).values + 1e-6 * te["prior_fail_rate"].fillna(0).values))

    logit = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                          LogisticRegression(max_iter=2000, C=0.5))
    logit.fit(tr[feats_all], tr["failed"])          # same training years as the trees
    s_logit = logit.predict_proba(te[feats_all])[:, 1]
    results.append(evaluate("logistic regression", yte, s_logit))

    variants = {"LightGBM (all features)": feats_all,
                "LightGBM without 311 complaints": [f for f in feats_all if f not in COMPLAINTS],
                "LightGBM without area fail rate": [f for f in feats_all if f not in AREA]}
    if have_tags:
        variants["LightGBM without note tags"] = [f for f in feats_all if f not in NOTE_TAGS]
    models, scores = {}, {}
    for name, feats in variants.items():
        # Train on 2019-2023, stop adding trees when 2024 stops improving, score 2025-2026.
        final = fit_lgb(tr[feats], tr["failed"], va[feats], va["failed"])
        mdl = final
        s = final.predict(te[feats], num_iteration=final.best_iteration)
        res = evaluate(name, yte, s)
        res["trees"] = mdl.best_iteration
        res["brier"] = brier_score_loss(yte, s)
        results.append(res)
        models[name], scores[name] = final, s

    # Bootstrap CI for the main model's AUC and its gain over the simple rule
    best = "LightGBM (all features)"
    s_best, s_rule = scores[best], te["last_n_violations"].fillna(0).values
    aucs, gains = [], []
    for _ in range(1000):
        i = rng.integers(0, len(yte), len(yte))
        aucs.append(roc_auc_score(yte[i], s_best[i]))
        gains.append(capture_at(yte[i], s_best[i], 0.2) - capture_at(yte[i], s_rule[i] + 1e-9 * rng.random(len(i)), 0.2))
    res = pd.DataFrame(results)
    res.loc[res.model == best, "roc_auc_ci95"] = f"{np.percentile(aucs, 2.5):.3f}-{np.percentile(aucs, 97.5):.3f}"
    REPORTS.mkdir(exist_ok=True); FIGS.mkdir(parents=True, exist_ok=True)
    res.round(4).to_csv(REPORTS / "model_results.csv", index=False)
    print(res.round(3).to_string(index=False))
    print(f"gain in fails found at top 20% vs simple rule: {np.mean(gains)*100:.1f} pts "
          f"(95% CI {np.percentile(gains, 2.5)*100:.1f} to {np.percentile(gains, 97.5)*100:.1f})")

    # Save model, importance, and test-set scores for the dashboard
    (ROOT / "models").mkdir(exist_ok=True)
    models[best].save_model(str(ROOT / "models" / "lightgbm.txt"), num_iteration=models[best].best_iteration)
    imp = pd.DataFrame({"feature": models[best].feature_name(),
                        "gain": models[best].feature_importance("gain", iteration=models[best].best_iteration)}).sort_values("gain", ascending=False)
    imp["gain_share"] = imp["gain"] / imp["gain"].sum()
    imp.to_csv(REPORTS / "feature_importance.csv", index=False)
    out = te[["inspection_id", "license_no", "dba_name", "address", "zip", "latitude", "longitude",
              "inspection_date", "results", "failed"]].copy()
    out["risk_score"] = s_best
    out["risk_decile"] = pd.qcut(out["risk_score"].rank(method="first"), 10, labels=range(1, 11)).astype(int)
    out.to_csv(ROOT / "dashboard" / "risk_scores_test.csv", index=False)
    json.dump({"features": feats_all, "train_years": "2019-2023", "validation_year": 2024,
               "test_years": "2025-2026", "trees": int(models[best].best_iteration)},
              open(ROOT / "models" / "model_card.json", "w"), indent=2)

    # Figures
    plot_capture(yte, {"Random order": rng.random(len(te)), "Simple rule": s_rule + 1e-9 * rng.random(len(te)),
                       "LightGBM model": s_best})
    plot_calibration(yte, s_best)
    plot_importance(imp)


def plot_capture(y, score_map):
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    fr = np.linspace(0, 1, 101)
    colors = {"Random order": "#9aa0a6", "Simple rule": "#f47230", "LightGBM model": "#257de0"}
    for name, s in score_map.items():
        ax.plot(fr * 100, [capture_at(y, s, f) * 100 if f > 0 else 0 for f in fr], label=name,
                color=colors[name], lw=2.2 if "LightGBM" in name else 1.6)
    ax.axvline(20, color="#ccc", ls="--", lw=1)
    ax.set_xlabel("Share of restaurants inspected, riskiest first (%)")
    ax.set_ylabel("Share of all failures found (%)")
    ax.set_title("Inspecting the riskiest restaurants first finds failures sooner\n(test years 2025-2026)", fontsize=11)
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIGS / "capture_curve.png"); plt.close(fig)


def plot_calibration(y, s):
    frac, mean = calibration_curve(y, s, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(4.8, 4.5), dpi=150)
    ax.plot([0, 1], [0, 1], color="#ccc", ls="--", lw=1)
    ax.plot(mean, frac, marker="o", color="#257de0")
    ax.set_xlabel("Predicted chance of failing"); ax.set_ylabel("Actual fail rate")
    ax.set_title("Predicted risk matches reality", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIGS / "calibration.png"); plt.close(fig)


def plot_importance(imp):
    top = imp.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    ax.barh(top["feature"], top["gain_share"] * 100, color="#257de0")
    ax.set_xlabel("Share of model's total gain (%)")
    ax.set_title("What drives the risk score", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIGS / "feature_importance.png"); plt.close(fig)


if __name__ == "__main__":
    main()
