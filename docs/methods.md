# Methods and details

The longer version of the [README](../README.md): how the data was prepared, every finding, how the AI step was checked, and what the technical terms mean.

## Getting the data into shape

All of it comes from Chicago's open data portal. That's 319,000 food inspections going back to 2010, plus every 311 "Restaurant Complaint" since 2018 (those are the calls people make when something at a restaurant worries them).

The violations come as one giant block of text per inspection. Splitting that apart was the first real job, and it turned into about a million rows, one for each violation along with the inspector's comment.

I narrowed it down to routine restaurant inspections since 2019. That left 39,539 inspections at 11,162 restaurants, and about a quarter of them failed. I also left re-inspections out of each restaurant's history. Those are follow-up visits to check that a problem got fixed, so nearly all of them pass, and counting them would make every restaurant look better than its last real inspection.

One thing caught me off guard. Chicago rewrote its food code in July 2018 and renumbered all the violations, so violation 38 used to mean *ventilation* and now means *pests*. My first pest feature mixed the two up. I only noticed when a chart label said "Ventilation" right next to a pest number. It's fixed now, and there's a test to make sure it stays fixed.

## So what predicts a fail?

The biggest clue is the one you'd probably guess: how the last visit went. Restaurants with zero violations last time failed 13% of the time. With 11 or more, that jumps to 43%.

![Fail rate by violations at the previous visit](../reports/figures/fail_rate_by_last_violations.png)

Pests show up again and again. The pest violation appears in 45% of failed inspections but only 7% of passed ones. Second place goes to violation 60, which is officially called "previous core violation corrected." Funny name, because it's actually given out when an old problem *wasn't* fixed.

![Violations in failed vs passed inspections](../reports/figures/violations_fail_vs_pass.png)

Summer is rougher too. August has a 28.5% fail rate and December has 19.0%. And chains fail less often than independent places, 19.3% compared to 25.5%. I wanted to make sure none of this was just luck, so I ran six statistical tests with a stricter bar for counting as real (see the jargon section below). Every one of them held up.

Then I wanted to know which of these still matter once you look at all of them together. Each extra violation at the last visit raises the odds of failing by about 11%, and chains have about 16% lower odds. Here's the part I liked: whether a restaurant *failed* last time stopped mattering at all. On its own, a past fail does predict another one (30.9% vs 22.2%). But once you know how many violations there were, the pass or fail grade adds nothing new. The count was doing all the work.

My biggest surprise was 311 complaints. I was sure they'd point right at the restaurants that were struggling. They didn't! Places with a complaint in the past year actually failed slightly *less* often at routine visits (22.7% vs 24.6%), and taking complaints out of the model changed nothing. The reason turned out to be simple. Of 14,019 complaints at restaurant addresses (2019 to 2026), 67% were followed by a complaint inspection at the same address within 60 days, and those complaint inspections failed 33% of the time. So complaints already get their own visit, and the problem is dealt with there instead of at the next routine inspection.

## The model

I trained on 2019 to 2023, used 2024 to fine-tune, and tested once on 2025 and 2026. Everything the model sees is something an inspector could have known that morning, like past results, how long it's been since the last visit, recent complaints, and how often restaurants nearby have been failing lately.

| How the next restaurant gets picked | Failures found in the first 20% of visits | AUC |
|---|---|---|
| Random order | 20% | 0.51 |
| Rule of thumb: most violations last time | 30% | 0.63 |
| Logistic regression | 34% | 0.67 |
| LightGBM | 34% | 0.67 |

The model beats the rule of thumb by 3.3 percentage points, and I'm fairly confident the real gain is somewhere between 1.7 and 4.9. It's not huge, but it's real. In the test years, that works out to about 75 more failing kitchens found in that first 20% of visits.

What I found most interesting is that the fancy model (LightGBM) and the simple one (logistic regression) tied. To me that says the signal comes from a few plain facts, not some hidden pattern only a complex model could find. I kept both in the results because I think the tie is worth knowing about.

## Reading the inspectors' notes with AI

The violation codes only tell part of the story. An inspector's note might say *"OBSERVED 20 MICE DROPPINGS ALONG WALL IN DRY STORAGE,"* or it might just say the pest control log was missing. Those are very different situations with the same code. So I had an AI model read each note and flag five things: pests actually seen, food at unsafe temperatures, handwashing problems, food thrown out, and repeat problems.

I used free, open-source models that run right on the computer, so it costs nothing to rerun and the data never leaves the machine. But I didn't want to just trust whatever the AI said. So I labeled 200 notes by hand first and scored each approach against them, with a simple keyword search as the thing to beat.

| Tagger | Precision | Recall | F1 | F1 for pests |
|---|---|---|---|---|
| Keyword search | 0.62 | 0.92 | 0.72 | 0.67 |
| Qwen 2.5, small (3B) | 0.67 | 0.80 | 0.66 | 0.58 |
| Qwen 2.5, bigger (7B) | 0.87 | 0.87 | **0.87** | **0.96** |
| Fast copy of the 7B | 0.91 | 0.71 | 0.79 | 0.83 |

Pests are where the AI really shines. Keyword search catches every real pest sighting, but it also flags every note about a missing pest log, so half of its "yes" answers are wrong. The bigger model actually reads the sentence and can tell the two apart. The small model did worse than plain keywords, which was a good reminder that using AI and having it work aren't the same thing.

Handwashing was tricky for everyone (the bigger model only got 0.66). A lot of notes mention a hand sink with no hot water, and honestly, is that a handwashing problem or a plumbing problem? The model and my labels disagreed in both directions about equally. I decided not to tweak the prompt to match my own labels, since that would just be grading my own homework.

The bigger model takes 10 to 20 seconds per note. For the 229,000 inspections that have notes, that's over a month of nonstop running. So instead I had it label about 500 random notes, then trained a much simpler, faster model to copy its answers. The copy tagged everything in under a minute. It's a bit more cautious than the original, but it still beats keyword search.

Did all of this make the risk model better? Nope, the AUC stayed at 0.67 either way. I still think it was worth it, because it found something real: even when you account for the violation count, restaurants where pests were actually *seen* last time have about 22% higher odds of failing next time. The violation count just already captured most of that for ranking purposes.

## Digging deeper: three harder questions

The code for this section is `src/deep_dive.py`, and every number below is saved in `reports/deep_dive.json`.

### Is it the restaurant, or where it is?

The recent fail rate in a ZIP code is one of the model's strongest inputs, and I wanted to know why. Chain restaurants are a handy natural experiment, since they follow the same rules and training in every location. If the ZIP effect were only about which kinds of restaurants open where, chains shouldn't feel it much.

They do. I took the 54 ZIP codes with at least 100 independent and 30 chain inspections. The fail rate of chain locations follows the fail rate of independents closely (correlation 0.77). That's about as strong as independents agree with themselves when I split them randomly in half, which is the most you could expect.

To rule out "different chains in different places," I compared each brand only with itself (a regression with brand fixed effects plus year and month, with errors clustered by restaurant, on 4,594 inspections from 79 brands). For every 10 points higher the independent fail rate in a ZIP, the same brand's fail rate was 6.5 points higher (95% CI 4.6 to 8.3, p < 0.001). Subway is the clearest single example: 10.6% fail in the lowest third of ZIP codes (236 inspections) and 19.1% in the highest third (404 inspections).

### Same findings, same grade?

A location effect could come from the kitchens (older buildings, more rodents) or from the grading. To separate the two, I held fixed exactly what each inspection found: which of 49 common violation types were cited, plus the number of priority and priority-foundation violations. Those alone explain a lot (pseudo R² 0.51). Then I added the ZIP code.

The ZIP code still mattered (likelihood ratio test, 223 on 56 degrees of freedom, p < 0.001). For the same set of findings, the odds of a fail were 1.97 times higher in a ZIP code at the 90th percentile of strictness than at the 10th. Applied to every inspection in the data, that's an average fail rate of 27.1% graded one way and 21.7% graded the other. So the area effect isn't explained by which violations were cited. It points to differences in the pass/fail call, though violation codes don't record how severe each problem was, so worse conditions under the same codes could also play a part. The public data has no inspector names or severity details to separate the two.

### Does the model over-target some areas?

I split ZIP codes into thirds by their fail rate before 2025 and looked at where the model's top 20% of visits would go in 2025 to 2026. The highest-fail third holds 34% of visits and 38% of fails, but gets 57% of the model's top-priority visits. Flagged restaurants in the lowest-fail third actually failed more often (46%) than flagged ones in the highest third (38%), so the bar to get flagged is higher in low-fail areas.

Without the ZIP fail rate, the highest-fail third gets 51% of top visits, flagged restaurants fail at about the same rate in every area (36% to 38%), and the model finds 31.7% of failures in its top 20% instead of 33.6%. Given the grading gap above, I'd use the version without the area feature for real scheduling: it's 2 points less effective and noticeably fairer.

### Are there "bad apple" restaurants?

If every restaurant had the same chance of failing, some would still fail again and again by bad luck. So I simulated that world 2,000 times for the 2,306 restaurants with at least five routine inspections between 2019 and 2024 (fail rate 21%), and compared it with reality.

| | Actual | If everyone had the same odds (95% range) |
|---|---|---|
| Never failed | 746 | 628 (585 to 670) |
| Failed 4 or more times | 83 | 37 (26 to 50) |

So there are real chronic failers and real reliably clean places, beyond what luck explains. But the chronic group is small, and it accounts for only 13% of the fails among these restaurants. The correlation between two inspections of the same restaurant is just 0.08 (estimated with a beta-binomial method of moments). Most fails come from ordinary places on a bad day, which is also why the risk model tops out around an AUC of 0.67.

![Repeat fails compared with chance](../reports/figures/repeat_fails_vs_chance.png)

### Do fixes stick?

After a routine fail (2019 to mid-2026, 9,434 fails), the city came back within 30 days 97% of the time, and 88% of those next visits were a pass or a pass with conditions. I looked for fails that never got a follow-up and found almost none, so nothing obvious is falling through the cracks.

The longer view is less rosy. Of 4,526 routine inspections that cited pests (violation 38, new food code only), 26% had pests cited again at the next routine inspection, compared with 14% for inspections without a pest citation. The median gap between those visits was about a year.

### A scheduling scenario

In the 2025 to 2026 test data, the 20% of routine visits the model rated lowest-risk failed 9.3% of the time, compared with 23.1% overall, and they held 8.1% of all fails. That's about 1,000 visits a year. Meanwhile, 1,675 routine visits in the same years went to kitchens with pests cited at their previous routine inspection, and 31.6% of those failed. A visit to the second group found a failure more than three times as often as a visit to the first. The data only covers visits that actually happened, so this compares the two groups at their regular visit times.

### What I'd tell the city, and why

Each recommendation in the README comes straight from a number above.

1. **Start with the riskiest fifth.** On 2025 to 2026 data the model finds 33.6% of failures in its top 20% of visits, compared with 19.6% in random order and 30.1% for the rule of thumb.
2. **Move pest-cited kitchens up.** Routine visits to kitchens with pests cited at their previous routine inspection failed 31.6% of the time (1,675 visits). The lowest-risk fifth failed 9.3% of the time (1,968 visits).
3. **Defer the lowest-risk fifth.** Those visits hold 8.1% of the test-year failures and add up to about 1,039 visits a year. Deferring them delays finding those failures rather than skipping them.
4. **Check pest problems sooner.** Pests were cited again at the next routine visit 26.0% of the time after a pest citation, versus 14.2% otherwise, with a median of 382 days between those visits. The data only shows what happened at the regular visit, so the best timing for an earlier check isn't something it can pin down.
5. **Drop the area feature.** See "Does the model over-target some areas?" above: 57% of top visits go to the highest-fail third of ZIP codes with it, 51% without it, at a cost of 1.9 points of failures found.
6. **Review grading consistency.** With the exact violations held fixed, the odds of a fail differ by about 2x between ZIP codes at the 10th and 90th percentiles. The public data has no inspector names and no measure of how severe each violation was, so it can't separate stricter grading from worse conditions recorded under the same codes. The city's own records (inspector assignments, full inspection reports) could.

## The technical ideas made simple

**Training on the past, testing on the future.** It's like studying with last year's exam and then taking this year's. If I'd let the model peek at this year's answers, its score would be meaningless. That's why it only gets graded on 2025 and 2026.

**Data leakage** is the sneaky version of peeking. If any clue from the day of the inspection (or later) slips into the data, the model looks amazing in testing and then falls flat in real life. Most of my tests are there to make sure that doesn't happen.

**AUC.** Show the model two restaurants, one that failed and one that passed. AUC is how often it picks the right one as riskier. Flipping a coin gets you 0.5 and a perfect model gets 1.0. Mine gets 0.67, which is good for setting priorities but definitely not a crystal ball.

**Logistic regression and LightGBM.** Logistic regression works kind of like a scorecard, where every factor adds or takes away a set number of points. LightGBM is more like a long game of twenty questions, where each answer decides what to ask next. It can find trickier patterns, but here there weren't any extra to find.

**Statistical tests.** Two identical groups of restaurants will never have exactly the same fail rate, just by chance. A chi-square test checks whether a gap is too big to be chance. And if you run lots of tests, something will look important by accident eventually, so I used a stricter bar for each one (that's the Bonferroni correction).

**Confidence intervals.** Instead of one number, it's a range I'm fairly sure the true answer falls in. I got mine by reshuffling the test data 1,000 times and watching how much the result moved around.

**Odds ratios.** Odds work like betting odds. One fail for every three passes is odds of 1 to 3. "22% higher odds" means those odds go up by 22%, with everything else held the same.

**Precision and recall.** Think of a smoke alarm. Precision is how often there's actually a fire when it goes off. Recall is how many real fires it catches. Keyword search is a jumpy alarm. It catches everything, but it goes off a lot when there's no fire.

**Distillation** is what I did with the two AI models. A slow expert labels a few hundred examples, and a fast apprentice learns to copy it, then does the rest of the work.

## Things to keep in mind

The local fail rate is the model's second most useful input, and the grading test above shows it partly reflects how an area grades, not only how its restaurants are run. With it, the model leans toward high-fail areas; without it, it's fairer and finds 31.7% of failures instead of 33.6%.

A few other caveats. A fail is an inspector's judgment call, which isn't quite the same as whether food is safe. New restaurants get weaker predictions because there's no history to go on. The 200 hand labels come from one person, so there's no measure of how often two people would disagree. And to decide whether a restaurant is a chain, I counted locations across the whole dataset, which includes a little information from the future. I tested this by counting only locations seen before each inspection: 1.4% of rows change, the AUC stays at 0.67, and the share of failures found in the top 20% moves from 33.6% to 33.4%.

