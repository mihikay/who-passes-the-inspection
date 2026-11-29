"""Teach a fast text classifier to copy the LLM, then tag every inspection.

The local LLM takes several seconds per inspection, which is too slow for 200,000+
inspections on a laptop. So we:
  1. let the LLM tag a random training pool of inspections (labels/notes_llm_train_pool.csv)
  2. train one TF-IDF + logistic regression classifier per tag on those LLM labels
  3. check the classifier against the 200 HAND labels (never used for training)
  4. run the classifier over every inspection's notes in seconds

Usage: python -m src.distill --model qwen2.5:7b
Outputs: data/interim/note_tags_all.parquet, data/interim/distilled_on_hand_sample.parquet
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.llm_tag import CACHE, TAGS

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
MAX_CHARS = 1500   # same cut the LLM and the hand labels saw


def all_notes() -> pd.DataFrame:
    v = pd.read_parquet(INTERIM / "violations.parquet")
    notes = (v.assign(t=v["violation_number"].astype(str) + ". " + v["comment"])
               .groupby("inspection_id")["t"].apply(" | ".join).str.slice(0, MAX_CHARS))
    return notes.rename("notes").reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="qwen2.5:7b", help="which LLM's labels to learn from")
    args = ap.parse_args()

    pool = pd.read_csv(ROOT / "labels" / "notes_llm_train_pool.csv")
    path = CACHE / f"{args.model.replace(':', '_')}.jsonl"
    llm = pd.DataFrame([json.loads(l) for l in path.read_text().splitlines()]).drop_duplicates("inspection_id", keep="last")
    train = pool.merge(llm[llm["_ok"]], on="inspection_id")
    gold = pd.read_csv(ROOT / "labels" / "hand_labels_200.csv")
    assert not set(train.inspection_id) & set(gold.inspection_id), "hand labels must not be in training"
    print(f"training on {len(train):,} LLM-labeled inspections")

    notes = all_notes()
    out = notes[["inspection_id"]].copy()
    on_gold = gold[["inspection_id"]].copy()
    for t in TAGS:
        y = train[t].astype(int)
        clf = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True, lowercase=True),
            LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced"))
        clf.fit(train["notes"], y)
        out[t] = clf.predict(notes["notes"]).astype(int)
        on_gold[t] = clf.predict(gold["notes"]).astype(int)
        print(f"  {t:22s} LLM positives in training: {y.sum():4d}   share tagged across all inspections: {out[t].mean():.1%}")
    out.to_parquet(INTERIM / "note_tags_all.parquet", index=False)
    on_gold.to_parquet(INTERIM / "distilled_on_hand_sample.parquet", index=False)
    print(f"tagged {len(out):,} inspections -> data/interim/note_tags_all.parquet")


if __name__ == "__main__":
    main()
