# Labeling guide for inspector notes

Each row in `hand_labels_200.csv` is one Chicago restaurant inspection (2019 or later).
The notes are cut at 1,500 characters, and the AI model and keyword rules saw the same cut text.
Labels were made by reading every note, without looking at any model output first.

Sample: 100 failed and 100 passing inspections (`Pass` or `Pass w/ Conditions`), picked at random with a fixed seed.

Mark each tag 1 (yes) or 0 (no):

| Tag | Yes when | No when |
|---|---|---|
| `pests_observed` | The inspector actually saw insects, rodents, or droppings (live, dead, droppings, rub marks, gnawed items). | Only gaps, openings, a missing pest log, a missing pest control report, or "no evidence of pests". |
| `unsafe_temperature` | Food was at an unsafe temperature: cold food above 41F, hot food below 135F, improper cooling, or improper thawing. | Only a thermometer is missing, or a cooler is broken but no food temperature is reported as unsafe. |
| `handwashing_problem` | A hand sink is missing, blocked, not working, or has no soap, paper towels, or drying device. Also when staff are seen not washing hands. | Only a missing hand washing sign, or hand sink use is mentioned with no problem. |
| `food_discarded` | The note says food was discarded, thrown out, destroyed, denatured, or voluntarily disposed of. | Food is only "instructed to be stored properly". |
| `repeat_issue` | The note says a violation is a repeat, was previously cited, or was not corrected from an earlier report. | No mention of earlier visits. |

When in doubt, the label follows the literal text, not a guess about what probably happened.

Judgment calls, applied the same way every time:
- A hand sink without hot water, or with a broken handle or faucet, counts as `handwashing_problem` = 1 (the sink is "not working" for handwashing).
- Birds count as `pests_observed` = 0; the tag is about insects and rodents.
- Being told to remove or replace ice is not `food_discarded`.
- "Still observed" or "not corrected" counts as `repeat_issue` = 1.
