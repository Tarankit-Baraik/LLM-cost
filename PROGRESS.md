# Progress

Resume rule: read this file and `git log`, then continue from the first unchecked item.

- [x] M0 project skeleton
- [x] M1 data loaders, exclusions log, monthly prices
- [x] M2 quality and cost estimates, policies, embedding gate
- [x] M3 confidence intervals, WildChat weighting, RouteLLM baseline
- [x] M4 shelf-life replay
- [x] M5 results page
- [x] M6 README, limitations, clean-clone check
- [x] Push to GitHub (done by the owner)

## Version 2

- [x] N0 MIT license, new layout, config.yaml
- [x] N1 features and data diagnostics
- [x] N2 models, tuning, ablation
- [x] N3 error analysis, SHAP, routing re-test, 2026 ratings
- [x] N4 dashboard
- [x] N5 API and deployment files
- [x] N6 report, README, one-command run, full download from scratch
- [x] N7 commit authors rewritten

### Version 2 rules, fixed before any version 2 model was trained (2026-12-30)

- **Tasks:** preference (which answer wins, ties count as half) and cost (log output tokens per answer).
- **Split:** first 70% of votes by time train and validate, last 30% test. Validation is three rolling time folds inside
  the training period. Votes sharing a session or prompt with a later part are dropped from the earlier part.
- **Selection:** the winner of each task is the model family with the lowest mean validation loss (log loss, or RMSE
  on log tokens). Test results never select anything.
- **"Better" means:** the winner's test log loss beats the best Bradley-Terry variant, including a leaderboard refitted
  every day, with a 95% paired bootstrap interval above zero. The best variant is the one with the lowest validation loss.
- **Router replacement:** the winner replaces the version 1 segment table only if its net utility on later votes beats
  that table with a 95% interval above zero, at the table's own 2-point lambda. The router under test uses both winners
  together: the preference winner for quality and the cost winner for tokens. Each winner alone is reported as well.
- **History features** use votes from earlier days only. During the test period they keep updating daily, as they would
  in production, while model weights stay frozen. The router is also scored with history frozen at the end of training.

### Changes after the rules were fixed

- **Bug fix:** one input, strength gap times price gap, did not change sign when models A and B were swapped, so the two
  chances did not add up to exactly 1. It now uses the size of the price gap. All preference tuning was repeated. The
  cost task does not use this input.

### Results of the final models on the test period, 2026-12-30

- **Preference: passed.** Blend of five, log loss 0.6625 against 0.6655 for the best Bradley-Terry variant (the version 1
  embedding router): gain 0.0029 [0.0022, 0.0037]. It also beats the leaderboard refitted daily (0.6668).
- **Cost: passed.** LightGBM, R² 0.506 against 0.166 for averages by model and prompt type.
- **Router: not passed.** Both winners together: +0.46 points of net utility [-1.35, 2.17] against the version 1 table. The
  live router therefore stays the version 1 table.
- **Found after the results:** the live router used the new length model for costs, a mix that was not the policy
  the rule had kept. It now uses version 1's average lengths. On test votes with the same detected prompt type it makes the
  same choice as the tested policy (346 of 346). The live prompt-type detector agrees with the audit's on 84% of test
  votes. With its labels the policy loses 1.54 points and saves 29.4%, against 1.57 and 27.3% with the audit's labels.
- All three boosted cost models stopped at the 1,500-tree cap, so a longer search might do slightly better. The cap was not
  raised after the fact.
- Refitting the preference models in a second folder gave bit-identical predictions.

### Rebuild from an empty clone

On 2026-12-30 the audit, replay, report and diagnostics steps ran in a fresh clone with a new environment and new downloads.
All 12 files in `results/` came out identical, and so did every diagnostic except the corrected input above. This run also
found a crash on first use, when three processes downloaded one file at the same time. It is fixed and has a test.

The model steps (fit, analysis, router, current, export) then ran in the same clone with the final code. Every metric,
prediction, SHAP value and interval came out identical; only timings differ. The exported model file differs by a few
bytes and gave identical answers to 20 test requests. Tuning was not repeated: the clone used the saved tuning files.

### Known contamination of the test period

- Version 1 already used this test period for its own policies.
- While checking the feature code on 2026-12-30, single-feature AUCs were printed on test votes. No feature was added,
  dropped or changed because of them. The feature list was fixed in `config.yaml` before that.
  One later change to the inputs: 75% of price gaps were missing, so days before a model's first LiteLLM listing now use
  its first listed price. Missing values, not AUC, prompted it.
- The analysis code was tried out in a throwaway copy with 20-tree models before tuning had finished. That printed test
  results of those tiny models. No setting was changed because of them.

## Decisions fixed before looking at results

Written on 2026-12-28, before any policy was evaluated.

- **Split:** the first 70% of votes by time train the policies. The last 30% test them. Training votes that share
  a session or an identical prompt with a test vote are dropped.
- **Candidate models:** priced in LiteLLM, at least 1,000 votes in training and 300 in test.
- **Prices:** the 2025-09-01 snapshot, the first with a price for every candidate.
- **Reference:** the single model with the highest training quality ("best single model").
- **Quality loss:** 50 minus the policy's expected win rate against the reference, in points.
- **M2 gate:** the embedding router passes only if its net utility on test votes beats the segment table, with a 95%
  interval above zero. Net utility = quality points minus lambda times cost. Lambda is the value at which the
  segment table's *training* loss is 2 points. Log loss is reported as a secondary check and does not decide.
- **Ridge strengths:** chosen on the last fifth of the training period, never on test votes.

## Changes made after the first results

- The first run mislabelled a policy: "single" chose one *quality ranking* but still changed model with prompt cost.
  It is now called "cost-only", and true constant policies ("one model") were added. The gate does not use either.
- The published `is_code` tag depends on the model's answer (35% for o3, 26% for Claude 3.7), so it would leak.
  Segments are now predicted from the prompt alone. This was changed before any policy was evaluated.
- Votes are weighted by week, because models and prompt mix both changed over time. Within a week, assignment is
  close to random (chi-square per degree of freedom about 1.1).

- The replay first ran only at the 2-point limit and showed no cost from stale prices. Limits of 5 and 8 points were
  then added, because cheaper policies use more of the models whose prices changed. The conclusion held.
- "Routers do not beat a random mix" was first read from the main scenario alone (1 of 24 settings). The other two
  scenarios disagree (7 and 15 of 24), so the page and README report all three.

## M2 gate: failed

Utility gain of the embedding router over the segment table on later votes: +0.13 points (95% interval -1.65 to
+1.98). It predicts votes slightly better (log loss 0.6654 against 0.6677), but this does not become better routing.
The gate also fails with no hidden tokens (-0.02 points) and at five times (+0.07). The embedding router stays in the results as a tested, rejected option.

## Corrections to PLAN.md

- "107 of 260 models left the price file" overstates retirement. LiteLLM deletes old rows in bulk (263 rows in
  September and 505 in October 2026). The replay uses published deprecation dates instead.
- Hidden reasoning tokens could be measured for three models from LLMRouterBench's arena-hard runs: Gemini 2.5 Pro
  bills 2.65 times its visible tokens, DeepSeek R1 3.58 times, Gemini 2.5 Flash 1.07 times. Other reasoning models
  use an assumed 3 times, and results are repeated at 1 and 5 times.
- `/recommend` API dropped: a static page answers the same question.

## Version 2.1

- [x] P1 API login, rate limit, metrics
- [x] P2 2026 models tested on newer open votes
- [x] P3 check for a company's own traffic
- [x] P4 tests on every push, daily live check, monthly refresh
- [x] P5 UMAP, smaller artifacts
- [x] P6 security review

### Rules for the 2026 vote test, fixed before any winner was read (2026-12-31)

LMArena published 6,390 web-development votes from July 2026 (`arena-webdev-preferences`). Only model names, dates and
counts were looked at before these rules were written.

- **Question:** do published ratings, which drive the 2026 recommendations, predict what people chose?
- **Ratings used:** the `coding` category, because the recommender uses it for code prompts. The main test takes the last
  table published before the first vote (2026-06-25), so no later information leaks in. The latest table is a second,
  weaker check.
- **Name match:** exact, after removing the `-webdev` ending. If a reasoning setting has no rating of its own, the best-rated
  setting of the same model stands in. Unnamed (`private-`) models and votes between two settings with one rating are left out.
- **Ratings carry over** if their log loss beats a coin flip with a 95% interval above zero, over resampled sessions. The
  formula is the recommender's own, with nothing fitted.
- **The points limit holds** if the model the rule picks at 5 points loses at most 5 points to the best-rated model, at the
  upper end of the 95% interval. Strengths for this come from a Bradley-Terry fit on all votes.
- **Reported without a verdict:** AUC, the slope between rating gap and vote, the limits 2 and 8, and the `overall` rating.
- **Known limits:** one month, one kind of task (building websites), no ties, and nobody knows how the published votes were
  selected.

### Results of the 2026 vote test

| Ratings of | Votes | AUC | Gain over a coin flip (log loss) | Real gap per rated gap |
|---|---|---|---|---|
| 2026-06-25 (main test) | 1,567 | 0.654 | 0.0247 [0.0195, 0.0308] | 2.3 [1.9, 2.7] |
| 2026-12-28 | 2,965 | 0.678 | 0.0269 [0.0231, 0.0308] | 2.9 [2.5, 3.3] |

- **Ratings carry over: passed.** The `overall` ratings do as well as the `coding` ones.
- **The 5-point limit holds: not passed.** The pick, `claude-sonnet-4-6`, lost -2.1 points [-11.5, 7.6] to `claude-opus-4-6`. The
  upper end is above 5. With the latest table, the pick `MiMo-V2.5-Pro` lost 12.6 [3.0, 20.8].
- **First run discarded:** two arguments of the log-loss function were swapped. The sign was an AUC of 0.65 next to a log loss
  worse than a coin flip, and a slope at the edge of its range. The rules did not change.

### Other results and decisions

- **Own-traffic check, tried on real data:** 900 agent sessions of June to December 2026 (`agent-arena-10k`, one of its files),
  with characters divided by four as tokens. It flagged a large shift in prompt length. For 11 models the log holds no
  reasoning text although they reason, so the check now reports them as "not in your bill column" instead of "no hidden
  tokens". Hidden-token ratios of up to 24 led to a higher input cap (50, was 20). The assumed ratio stays at 3.
- **Monthly refresh, tried for real:** in a clean copy without the last two months it added December 2026 and found the same
  LiteLLM commit as the original build.
- **`artifacts/`: 24.8 MiB, was 29.7.** Tables and the model file are packed better. Every table is equal value by value, and
  18 test answers are identical.
- **UMAP** has its own script, because it needs an older numpy than the project.
- **Not re-run for 2.1:** tuning, fit, analysis and router. Their code changed only in how tables are written.
- **`caveman learn`** scored the agent set-up of the build machine 78 of 100. Its only reducible finding was one built-in skill
  of 51 tokens, so nothing was changed.
- **Left out:** paid hosting and a paid live test of current models.

## Version 3: the website

- [x] W1 missing insights computed: taste for length and format, outcomes, concentration of tokens, price of quality, confidence, learning curve, loss by prompt type
- [x] W2 stored results packed for the browser (`src/site.py`)
- [x] W3 website in place of the first dashboard, in two themes, for desktop and phone
- [x] W4 every control used by a script in Chromium, Firefox and WebKit
- [x] W5 code review and design review, all findings fixed

### Decisions

- **One component inside Streamlit, no framework and no build step.** The hosting stays as it is. Python runs only for live predictions.
- **The new insights are descriptive.** They were computed after the main analysis, and no rule was fixed for them in advance.
- **The opening picture is a chart.** Each thread is one audited model: its end is the win rate, its colour the price rank.
- **The addresses of the old dashboard still work**, such as `/errors` and `/whatif`.

### Checks (2027-01-01)

- `scripts/click_through.js` opens every section and uses every option, slider, table and chart on 13 pages, in both themes. No fault at
  390, 768 and 1440 pixels in Chromium, nor at 1280 in Firefox 162 and WebKitGTK 2.52, the engine family of Safari. GitHub now runs
  it on every push.
- Also passed: slow and failed downloads, empty selections, keyboard only, touch, back button, old addresses, markup and 20,000
  characters in a prompt, and a sandboxed frame like the one Streamlit's hosting uses.
- axe-core finds no accessibility fault on any page. Both chart palettes pass the checks for colour blindness and contrast.
- Layout shift on first load fell from 0.72 to 0.07 on desktop and from 1.0 to 0 on a phone-sized screen.
- Streamlit sends no cache rule for stored files and repeats the whole file on every visit. The site therefore reuses the
  browser's copy, and a new version of the data gets a new address. A second visit downloads none of the stored results.
- **Not checked:** physical phones and Safari itself on a Mac or iPhone.

### Found by the reviews and fixed

- A model changed during a live prediction put the wrong name on its result.
- On touch screens, chart details closed when the finger lifted.
- An emptied field that was hidden again blocked the Predict button without a message.
- The Explore page showed "Log" while it drew a normal scale.
- One line of the scorecard was fixed text. It now reads the stored result.
- The navigation was hard to read over bright charts, and the charts on the home page did not say what they measure.

### After the first deploy (2027-01-01)

- The live site failed for anyone who opened it before the reboot. Streamlit answered the data request with its own page, and the
  browser kept that page as the data. The site now rejects such an answer and asks the server again.
- The click-through script covers this case. Its check for failed promises had never run, because it stood behind a comment. It
  runs now and finds nothing.

### Design revision (2027-01-02)

- Logo: a network of 26 points and 90 lines in the uneven shape of an obsidian shard (`web/logo.svg`). The browser-tab icon is a simpler drawing of it (`web/icon.svg`), because 90 lines blur at 16 pixels. It floats at
  the top left without a frame. While scrolling the word fades, and the symbol stays and lies behind the content. The mouse wheel scrolls smoothly (`smooth` in `web/kit.js`). Space, Page Down, Home and End scroll
  as soon as the page opens. In short windows the threads sit lower, so they never pass behind the buttons (measured at 12 window sizes).
- The opening picture explains itself in one line, with an instruction below. Every thread can now be identified along its whole
  length, by mouse or by touch. Before, this worked only at the right edge and not by touch.
- The text on all pages is shorter and more formal. No result or limit was removed.
- The themes fade into each other, where the browser supports view transitions. The light header is translucent, and chart labels
  have no outline.
