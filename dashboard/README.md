# Dashboard data

These files feed a Tableau dashboard of the project's results. Each one is produced by the pipeline.

| File | What it holds | What it shows |
|---|---|---|
| `risk_scores_test.csv` | Every 2025-2026 routine inspection with its risk score, risk decile, result and location | A map of restaurants by predicted risk, and how often each risk decile actually failed (from 7% in the lowest tenth to 44% in the highest) |
| `fail_rate_by_year.csv` | Fail rate per year since 2019 | About one in four routine inspections fails, every year |
| `fail_rate_by_month.csv` | Fail rate by calendar month | Late summer is the worst time of year |
| `fail_rate_by_zip.csv` | Fail rate per ZIP code | Where failures cluster across the city |
| `zip_chain_vs_independent.csv` | Chain and independent fail rates per ZIP code | Chains fail more in the same ZIP codes where independents do |
| `violations_fail_vs_pass.csv` | How often each violation appears in failed vs passed inspections | Pests and unfixed old problems mark the fails |
| `chain_vs_independent.csv` | Fail rate for chains and independents | Chains fail less overall |
| `repeat_offenders.csv` | Restaurants with the most routine fails | The small group of chronic failers |
| `days_to_fix.csv` | Days from a fail to the next visit, and how many passed then | The city follows up fast |
| `complaints_by_year.csv` | 311 restaurant complaints per year | Complaint volume over time |
