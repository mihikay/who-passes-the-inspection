"""Run the whole project from the command line, one step or all of them.

  python -m src.cli all             everything after the download (uses cached LLM labels if present)
  python -m src.cli ingest sql      just those steps, in that order
  python -m src.cli --list          show the steps

The LLM steps need Ollama running locally (https://ollama.com) with the model pulled.
They are slow, so `all` skips them and reuses the cached labels in labels/llm_cache/.
"""
from __future__ import annotations

import argparse
import subprocess
import sys

STEPS = {
    "download": (["src.download"], "fetch raw data from the Chicago open data portal (~350 MB)"),
    "ingest":   (["src.ingest"], "clean raw CSVs into tidy parquet tables"),
    "sql":      (["src.run_sql"], "build DuckDB and run the SQL analysis -> dashboard/*.csv"),
    "tag-hand": (["src.llm_tag", "--input", "labels/notes_sample_200.csv", "--model", "qwen2.5:7b"],
                 "LLM tags the 200 hand-labeled notes (slow, needs Ollama)"),
    "tag-pool": (["src.llm_tag", "--input", "labels/notes_llm_train_pool.csv", "--model", "qwen2.5:7b", "--limit", "600"],
                 "LLM tags the training pool for the fast classifier (slow, needs Ollama)"),
    "distill":  (["src.distill", "--model", "qwen2.5:7b"], "train fast classifier on LLM labels, tag every inspection"),
    "validate": (["src.validate_llm"], "score keywords, LLMs and the fast classifier against the hand labels"),
    "features": (["src.features"], "build the model table (one row per routine inspection)"),
    "eda":      (["src.eda"], "story charts -> reports/figures/"),
    "stats":    (["src.stats_tests"], "statistical tests -> reports/stats_tests.csv"),
    "train":    (["src.train"], "train and test the risk model -> reports/, dashboard/, models/"),
    "deep":     (["src.deep_dive"], "repeat offenders, place vs restaurant, after a fail -> reports/deep_dive.json"),
}
ALL = ["ingest", "sql", "distill", "validate", "features", "eda", "stats", "train", "deep"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("steps", nargs="*", help="step names, or 'all'")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list or not args.steps:
        for k, (_, desc) in STEPS.items():
            print(f"  {k:9s} {desc}")
        return
    steps = ALL if args.steps == ["all"] else args.steps
    for s in steps:
        if s not in STEPS:
            sys.exit(f"unknown step '{s}'. Try --list")
        print(f"\n=== {s}: {STEPS[s][1]}")
        subprocess.run([sys.executable, "-m", *STEPS[s][0]], check=True)


if __name__ == "__main__":
    main()
