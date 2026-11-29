"""Tag inspector notes with a local LLM (Ollama), and with a simple keyword baseline.

Each inspection's notes get five yes/no tags. The definitions match
labels/LABELING_GUIDE.md, which is what the hand labels follow.

  pests_observed       insects, rodents or their droppings were actually seen
  unsafe_temperature   food was held at an unsafe temperature
  handwashing_problem  hand sink missing, blocked or without soap/towels, or staff not washing hands
  food_discarded       the inspector had food thrown out
  repeat_issue         the inspector says a problem was cited before and not fixed

Usage:
  python -m src.llm_tag --input labels/notes_sample_200.csv --model qwen2.5:7b
Results are cached in labels/llm_cache/<model>.jsonl, so a run can be stopped and resumed.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "labels" / "llm_cache"   # small, so it is committed and others can skip the slow step
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
NETWORK_ERR = re.compile(r"urlopen error|Remote end closed|Connection (refused|reset)|timed out")

TAGS = ["pests_observed", "unsafe_temperature", "handwashing_problem", "food_discarded", "repeat_issue"]

PROMPT = """You read restaurant health inspection notes from the City of Chicago and answer with JSON only.
Return these keys, each true or false:
- pests_observed: the inspector actually SAW insects, rodents, or droppings (live, dead, or droppings/rub marks). False if the note only mentions gaps, openings, missing pest logs, or "no evidence".
- unsafe_temperature: food was found at an unsafe temperature (cold food above 41F, hot food below 135F, improper cooling or thawing). False if only a thermometer is missing.
- handwashing_problem: a hand washing sink is missing, blocked, not working, or lacks soap or paper towels, OR staff did not wash hands.
- food_discarded: the inspector says food was discarded, thrown out, destroyed, or voluntarily disposed of.
- repeat_issue: the inspector says a violation is a repeat, was previously cited, or was not corrected from an earlier visit.

Notes:
{notes}
"""

# Keyword baseline: what you would write in 5 minutes with regex. It ignores negation
# ("no evidence of rodents"), which is exactly what the LLM should handle better.
KEYWORDS = {
    "pests_observed": r"rodent|mice|mouse|rat\b|rats\b|roach|insect|droppings|flies|fly\b|pest",
    "unsafe_temperature": r"temperature|\d+(\.\d+)?\s*f\b|degrees|cold holding|hot holding",
    "handwashing_problem": r"hand ?(washing|sink)|soap|paper towel|wash(ed)? hands",
    "food_discarded": r"discard|thrown out|throw out|destroy|disposed|denatur",
    "repeat_issue": r"repeat|previous(ly)? cited|not corrected|prior report",
}


def keyword_tags(notes: str) -> dict[str, bool]:
    t = (notes or "").lower()
    return {k: bool(re.search(p, t)) for k, p in KEYWORDS.items()}


def ask(model: str, notes: str, timeout: int = 900) -> dict:
    body = {"model": model, "prompt": PROMPT.format(notes=notes), "format": "json", "stream": False,
            "options": {"temperature": 0, "num_ctx": 2048, "seed": 7}}
    req = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=timeout))
    out = json.loads(r["response"])
    # Validate the model's output: every tag must be present and boolean.
    clean = {}
    for k in TAGS:
        val = out.get(k)
        if isinstance(val, str):
            val = val.strip().lower() in {"true", "yes", "1"}
        clean[k] = bool(val) if val is not None else None
    clean["_ok"] = all(clean[k] is not None for k in TAGS)
    clean["_seconds"] = r.get("total_duration", 0) / 1e9
    return clean


def run(model: str, df: pd.DataFrame) -> pd.DataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{model.replace(':', '_')}.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            if NETWORK_ERR.search(rec.get("_error", "")):
                continue          # the server was down, not the model's fault: ask again
            done[rec["inspection_id"]] = rec
    todo = df[~df["inspection_id"].isin(done)]
    print(f"{model}: {len(done)} cached, {len(todo)} to go", flush=True)
    with open(path, "a") as fh:
        for i, row in enumerate(todo.itertuples(), 1):
            t0 = time.time()
            try:
                rec = ask(model, row.notes)
            except Exception as e:  # keep going; failures are counted in validation
                rec = {k: None for k in TAGS} | {"_ok": False, "_error": str(e)[:200]}
            rec["inspection_id"] = int(row.inspection_id)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            done[rec["inspection_id"]] = rec
            if i % 25 == 0:
                print(f"  {i}/{len(todo)}  last {time.time() - t0:.1f}s", flush=True)
    res = pd.DataFrame([done[i] for i in df["inspection_id"] if i in done])
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Tag inspector notes with a local LLM via Ollama.")
    ap.add_argument("--input", type=Path, required=True, help="CSV with inspection_id and notes columns")
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    df = pd.read_csv(args.input)
    if args.limit:
        df = df.head(args.limit)
    res = run(args.model, df)
    print(f"done: {len(res)} rows, valid JSON: {res['_ok'].mean():.1%}")


if __name__ == "__main__":
    main()
