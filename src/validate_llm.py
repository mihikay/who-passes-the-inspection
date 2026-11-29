"""Check the AI tags against the hand labels before trusting them.

Compares three taggers on the same 200 hand-labeled inspections:
  keywords      simple regex rules (baseline)
  qwen2.5:3b    small local LLM
  qwen2.5:7b    larger local LLM
and, if present, the fast "distilled" classifier trained on LLM labels.

Writes:
  reports/llm_validation.csv       precision / recall / F1 / kappa per tag and tagger
  reports/llm_disagreements.csv    every case where the best LLM and the hand label disagree
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, precision_score, recall_score

from src.llm_tag import CACHE, TAGS, keyword_tags

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
MODELS = ["qwen2.5:3b", "qwen2.5:7b"]


def load_llm(model: str) -> pd.DataFrame | None:
    path = CACHE / f"{model.replace(':', '_')}.jsonl"
    if not path.exists():
        return None
    recs = [json.loads(l) for l in path.read_text().splitlines()]
    df = pd.DataFrame(recs).drop_duplicates("inspection_id", keep="last")
    return df


def bootstrap_f1(y, p, n=2000, seed=0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0 and p[i].sum() == 0:
            continue
        vals.append(f1_score(y[i], p[i], zero_division=0))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def score(name: str, gold: pd.DataFrame, pred: pd.DataFrame, extra: dict | None = None) -> list[dict]:
    m = gold.merge(pred, on="inspection_id", suffixes=("", "_pred"))
    rows = []
    for t in TAGS:
        y = m[t].astype(int)
        p = m[f"{t}_pred"].fillna(False).astype(int)
        lo, hi = bootstrap_f1(y, p)
        rows.append({"tagger": name, "tag": t, "n": len(m), "positives": int(y.sum()),
                     "precision": precision_score(y, p, zero_division=0),
                     "recall": recall_score(y, p, zero_division=0),
                     "f1": f1_score(y, p, zero_division=0), "f1_ci_low": lo, "f1_ci_high": hi,
                     "kappa": cohen_kappa_score(y, p), "accuracy": (y == p).mean(), **(extra or {})})
    return rows


def main() -> None:
    gold = pd.read_csv(ROOT / "labels" / "hand_labels_200.csv")
    results = []

    kw = pd.DataFrame([{"inspection_id": i, **keyword_tags(n)} for i, n in zip(gold.inspection_id, gold.notes)])
    results += score("keywords", gold, kw)

    best, best_f1 = None, -1
    for model in MODELS:
        llm = load_llm(model)
        if llm is None:
            continue
        llm = llm[llm["inspection_id"].isin(gold["inspection_id"])]
        extra = {"valid_json_rate": llm["_ok"].mean(), "avg_seconds": llm["_seconds"].mean()}
        rows = score(model, gold, llm[["inspection_id"] + TAGS], extra)
        results += rows
        macro = np.mean([r["f1"] for r in rows])
        if macro > best_f1:
            best, best_f1 = (model, llm), macro

    distilled = ROOT / "data" / "interim" / "distilled_on_hand_sample.parquet"
    if distilled.exists():
        results += score("distilled (TF-IDF + logistic)", gold, pd.read_parquet(distilled))

    res = pd.DataFrame(results)
    REPORTS.mkdir(exist_ok=True)
    res.round(3).to_csv(REPORTS / "llm_validation.csv", index=False)
    summary = res.groupby("tagger", sort=False)[["precision", "recall", "f1", "kappa"]].mean().round(3)
    print("Macro average over the 5 tags:\n", summary.to_string())
    print("\nF1 by tag:\n", res.pivot(index="tag", columns="tagger", values="f1").round(2).to_string())

    if best:
        model, llm = best
        m = gold.merge(llm, on="inspection_id", suffixes=("", "_llm"))
        dis = []
        for t in TAGS:
            bad = m[m[t].astype(bool) != m[f"{t}_llm"].fillna(False).astype(bool)]
            for r in bad.itertuples():
                dis.append({"inspection_id": r.inspection_id, "tag": t, "hand_label": int(getattr(r, t)),
                            "llm_label": int(bool(getattr(r, f"{t}_llm"))), "notes": r.notes})
        pd.DataFrame(dis).to_csv(REPORTS / "llm_disagreements.csv", index=False)
        print(f"\nbest LLM: {model}; {len(dis)} disagreements written to reports/llm_disagreements.csv")


if __name__ == "__main__":
    main()
