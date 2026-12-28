# Progress

Resume rule: read this file and `git log`, then continue from the first unchecked item.

- [x] M0 project skeleton
- [x] M1 data loaders, exclusions log, monthly prices
- [x] M2 quality and cost estimates, policies, embedding gate
- [x] M3 confidence intervals, WildChat weighting, RouteLLM baseline
- [x] M4 shelf-life replay
- [x] M5 results page
- [x] M6 README, limitations, clean-clone check
- [ ] Push to GitHub (waits for the repository owner to link GitHub to this workspace)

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
