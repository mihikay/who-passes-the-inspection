"""Story charts for the README, made from the SQL outputs and the model table.

Usage: python -m src.eda      (run after `src.run_sql` and `src.features`)
Outputs: reports/figures/fail_rate_by_month.png, violations_fail_vs_pass.png,
         fail_rate_by_last_violations.png, fail_rate_by_year.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DASH, FIGS = ROOT / "dashboard", ROOT / "reports" / "figures"
BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGS / name, dpi=150, facecolor="white")
    plt.close(fig)


def by_month():
    m = pd.read_csv(DASH / "fail_rate_by_month.csv")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar(m["month"], m["fail_rate_pct"], color=BLUE, width=0.7)
    ax.set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    hi, lo = m.loc[m.fail_rate_pct.idxmax()], m.loc[m.fail_rate_pct.idxmin()]
    for r in (hi, lo):
        ax.annotate(f"{r.fail_rate_pct:.1f}%", (r.month, r.fail_rate_pct), ha="center", va="bottom",
                    xytext=(0, 3), textcoords="offset points", color=INK)
    ax.set_ylabel("Routine inspections failed (%)")
    ax.set_title("More restaurants fail in late summer", loc="left")
    ax.grid(axis="y", color="#eeeeee"); ax.set_axisbelow(True)
    save(fig, "fail_rate_by_month.png")


def by_year():
    y = pd.read_csv(DASH / "fail_rate_by_year.csv")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(y["year"], y["fail_rate_pct"], color=BLUE, lw=2, marker="o", ms=6)
    ax.set_ylim(0, max(35, y.fail_rate_pct.max() + 5))
    ax.set_ylabel("Routine inspections failed (%)")
    ax.set_title("About one in four routine inspections fails, every year", loc="left")
    ax.grid(axis="y", color="#eeeeee"); ax.set_axisbelow(True)
    save(fig, "fail_rate_by_year.png")


def violations():
    v = pd.read_csv(DASH / "violations_fail_vs_pass.csv")
    # Titles from the current food code only (numbers meant different things before 2018-07-01).
    vv = pd.read_parquet(ROOT / "data" / "interim" / "violations.parquet")
    new_ids = pd.read_parquet(ROOT / "data" / "interim" / "inspections.parquet",
                              columns=["inspection_id", "new_food_code"]).query("new_food_code")["inspection_id"]
    titles = (vv[vv.inspection_id.isin(new_ids)].groupby("violation_number")["violation_title"]
                .agg(lambda s: s.mode().iat[0]).str.capitalize())
    titles[60] = "Previous core violation NOT corrected"   # official title reads like the opposite
    v["gap"] = v["pct_of_fails"] - v["pct_of_passes"]
    v = v.sort_values("gap", ascending=False).head(8).iloc[::-1]
    short = v["violation_number"].map(titles).map(lambda t: t if len(t) <= 46 else t[:44].rsplit(" ", 1)[0] + "...")
    labels = v["violation_number"].astype(str) + ". " + short
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ypos = range(len(v))
    ax.barh([i + 0.2 for i in ypos], v["pct_of_fails"], height=0.36, color=ORANGE, label="Failed inspections")
    ax.barh([i - 0.2 for i in ypos], v["pct_of_passes"], height=0.36, color=GRAY, label="Passed inspections")
    ax.set_yticks(list(ypos), labels, fontsize=8.5)
    ax.set_xlabel("Share of inspections where this violation was cited (%)")
    ax.set_title("Pests and unfixed old problems mark the fails", loc="left")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", color="#eeeeee"); ax.set_axisbelow(True)
    save(fig, "violations_fail_vs_pass.png")


def by_last_violations():
    df = pd.read_parquet(ROOT / "data" / "processed" / "model_table.parquet",
                         columns=["last_n_violations", "failed"]).dropna()
    df["bucket"] = pd.cut(df["last_n_violations"], [-1, 0, 2, 4, 6, 8, 10, 999],
                          labels=["0", "1-2", "3-4", "5-6", "7-8", "9-10", "11+"])
    g = df.groupby("bucket", observed=True)["failed"].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar(g.index.astype(str), g["mean"] * 100, color=BLUE, width=0.7)
    for i, (rate, n) in enumerate(zip(g["mean"], g["size"])):
        ax.annotate(f"{rate:.0%}", (i, rate * 100), ha="center", va="bottom", xytext=(0, 3),
                    textcoords="offset points", color=INK, fontsize=9)
    ax.set_xlabel("Violations cited at the previous routine inspection")
    ax.set_ylabel("Failed this time (%)")
    ax.set_title("More violations last time, higher chance of failing this time", loc="left")
    ax.grid(axis="y", color="#eeeeee"); ax.set_axisbelow(True)
    save(fig, "fail_rate_by_last_violations.png")


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    by_month(); by_year(); violations(); by_last_violations()
    print(f"charts written to {FIGS.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
