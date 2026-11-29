# Who passes the inspection?

Chicago has about 11,000 restaurants and not nearly enough health inspectors to be everywhere at once. I wanted to know if you could guess which restaurants are most likely to fail, so inspectors could visit those first.

You can, a bit. I trained a model on Chicago's public inspection records and tested it on 2025 and 2026, which it had never seen. Visiting the riskiest 20% of restaurants first would catch **34% of all failures**. Random order catches 20%, and a simple rule of thumb ("go back to whoever had the most violations last time") catches 30%.

![Share of failures found when inspecting the riskiest restaurants first](reports/figures/capture_curve.png)

Find 20% on the bottom and look up. Blue is my model, orange is the rule of thumb, gray is random.

**Built with:** Python (pandas, scikit-learn, LightGBM, statsmodels), SQL in DuckDB, a local AI model (Qwen 2.5 through Ollama), and pytest. Dashboard-ready CSVs for Tableau.

## What I found

The basics first. How the last visit went is the biggest clue: zero violations last time and 13% fail, 11 or more and it's 43%. Pests show up in 45% of failed inspections and only 7% of passed ones. Summer is worse than winter, and chains fail less than independents.

311 complaints didn't help predict routine inspections at all, and I found out why. Two thirds of complaints get their own inspection within 60 days, and those fail 33% of the time. The problem gets caught there, before the next routine visit comes around.

Those felt a little obvious, so I dug deeper, checking each answer against pure chance.

**Is it the restaurant, or where it is?** Chains run the same playbook everywhere, so a Subway should be a Subway no matter the neighborhood. It isn't. Subway locations in the ZIP codes where independent restaurants fail most often failed 19% of the time, compared with 11% in the ZIP codes where they fail least. Across 79 chain brands, comparing each brand only with itself, the pattern held strongly (p < 0.001).

![Chain fail rates by ZIP code group](reports/figures/chains_by_zip.png)

**Are there "bad apple" restaurants?** Some, but fewer than you'd think. Among 2,306 restaurants inspected at least five times, 83 failed four or more times, about twice what luck alone would produce (37). But they account for only 13% of the fails in that group. Most fails come from ordinary restaurants having a bad day.

**Do fixes stick?** In the short term, yes. The city goes back within 30 days after 97% of fails, and 88% pass that follow-up. Pests are the exception over the longer run, as you'll see below.

## What I'd tell the city

Start each cycle with the riskiest fifth of restaurants. That alone finds 34% of the failures instead of 20%.

Put kitchens that had pests last time near the top of the list. Their routine visits ended in a fail 32% of the time, compared with 9% for the lowest-risk fifth.

Those lowest-risk visits can wait. Pushing them back frees up about 1,000 inspections a year and misses only about 8% of failures.

Use some of that time to check on pest problems sooner. A quarter of kitchens cited for pests had them again at their next routine visit, about a year later. For everyone else it was 14%.

Leave neighborhood out of the model. Including it sends 57% of the top-priority visits to the highest-fail third of ZIP codes, even though they hold 38% of the failures. Without it that drops to 51%, and the model finds 31.7% of failures in its first 20% instead of 33.6%. I think that's a fair trade.

And look at how consistently different areas grade. Inspections that cited exactly the same violations had about twice the odds of being marked a fail in some ZIP codes compared with others. The public data doesn't name inspectors or describe how bad each violation was, so it can't say whether that's stricter grading or worse conditions hiding behind the same violation codes. That's exactly what an internal review could answer.

## The model

I trained on 2019 to 2023, tuned on 2024, and tested once on 2025 to 2026. Every input is something an inspector could have known that morning.

| How the next restaurant gets picked | Failures found in first 20% | AUC |
|---|---|---|
| Random order | 20% | 0.51 |
| Rule of thumb | 30% | 0.63 |
| Logistic regression | 34% | 0.67 |
| LightGBM | 34% | 0.67 |

AUC is how often the model ranks a failing restaurant above a passing one. A coin flip scores 0.5.

The 3.3-point gain over the rule of thumb is small but real (95% confidence interval: 1.7 to 4.9), or about 75 more failing kitchens found early in the test years. The fancy model and the simple one tied, so the signal comes from a few plain facts.

## Checking the AI before trusting it

Violation codes can't tell a mouse sighting from a missing pest-control log, but inspector notes can. So a free AI model, running locally, read each note and flagged things like pests actually seen. Before trusting it, I scored it against 200 hand-labeled notes. It got an F1 score of 0.87 (a balance of "is it right when it says yes" and "does it catch the real yeses"), versus 0.72 for keyword search. A smaller AI model did worse than keywords, a good reminder to always check.

The tags didn't improve the ranking, but they did show that pests actually *seen* at the last visit raise the odds of failing next time by about 22%, even after accounting for the violation count.

## Limitations

- A fail is an inspector's judgment call, which isn't the same as food actually being unsafe.
- New restaurants get weaker predictions, since there's no history yet.
- The 200 hand labels come from one person, so they have their own blind spots.

The full write-up, with every finding, the AI scores for each tag, and plain-English explanations of the stats, is in [docs/methods.md](docs/methods.md).

## Try it yourself

```bash
pip install -r requirements.txt
python -m src.download     # about 350 MB from data.cityofchicago.org
python -m src.cli all      # cleaning, SQL, features, stats, model, charts
python -m pytest tests
```

The AI step needs [Ollama](https://ollama.com) and takes hours, so `all` reuses the labels saved in `labels/llm_cache/`.

- `src/` pipeline steps
- `sql/` SQL queries (window functions, CTEs)
- `labels/` hand labels, labeling guide, saved AI labels
- `reports/` results and charts
- `dashboard/` the data behind the Tableau dashboard
- `docs/` the detailed write-up

Data: City of Chicago [Food Inspections](https://data.cityofchicago.org/d/4ijn-s7e5) and [311 Service Requests](https://data.cityofchicago.org/d/v6vf-nfxy), under the City's open data terms.

Questions or ideas? Find me on [LinkedIn](https://www.linkedin.com/in/mihikayadav/).
