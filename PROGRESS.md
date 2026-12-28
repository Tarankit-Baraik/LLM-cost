# Progress

Resume rule: read this file and `git log`, then continue from the first unchecked item.

- [x] M0 project skeleton (repo access is still missing, so commits are local)
- [ ] M1 data loaders, exclusions log, monthly prices
- [ ] M2 quality and cost estimates, policies, embedding gate
- [ ] M3 confidence intervals, WildChat weighting, RouteLLM baseline
- [ ] M4 shelf-life replay
- [ ] M5 results page
- [ ] M6 README, limitations, clean-clone check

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

## Corrections to PLAN.md

- "107 of 260 models left the price file" overstates retirement. LiteLLM deletes old rows in bulk (263 rows in
  September and 505 in October 2026). The replay uses published deprecation dates instead.
- Hidden reasoning tokens could be measured for three models from LLMRouterBench's arena-hard runs: Gemini 2.5 Pro
  bills 2.65 times its visible tokens, DeepSeek R1 3.58 times, Gemini 2.5 Flash 1.07 times. Other reasoning models
  use an assumed 3 times, and results are repeated at 1 and 5 times.
- `/recommend` API dropped: a static page answers the same question.
