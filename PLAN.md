# Enterprise LLM Cost Router: review, critique and build plan

Date: 2026-12-28. Status: waiting for approval. No project code has been written.

Evidence labels: **[measured]** means computed for this review on real data. **[read]** means read at the source. **[search]** means seen only in search results.

## 1. Verdict

**Do not build it as written (58/100). Build the redesigned version (78/100).**

The original plan trains a classifier that picks a model per prompt. Three things undercut it:

1. **The claimed gap is closed.** MultiTurnRoute (November 2026) measured routing quality on WildChat traffic, including prompt-cache cost.
2. **The classifier has almost no signal.** On 14,247 real human votes, prompt text barely improved the prediction of when a cheap model is good enough.
3. **The baseline flatters the router.** "Everything goes to one frontier model" is easy to beat, because expensive models are not reliably better.

**Redesign: a routing auditor.** Given a traffic mix and today's prices, it answers three questions with confidence intervals:

- Do you need a router, or only a better default model?
- What does each option cost, and how much quality does it lose?
- How long does that answer stay valid as prices change and models retire?

## 2. Critique of the review document

### Wrong or outdated

| Claim in the review | Finding |
|---|---|
| Measuring quality on WildChat traffic is an open gap | Closed. MultiTurnRoute rated 9 models on every turn of 3,996 WildChat and LMSYS conversations, and its cost model covers prompt caching. [read] Its data is not public yet. [read] |
| RouteLLM is the more important baseline to beat | It ranks 50th of 51 on RouterArena. Keep it as a reference, not as the target. [read] |
| Not Diamond ranks last on RouterArena | It now ranks 47th of 51. [read] |
| The 55K/140K arena data "removes the license problem" | Only partly. In the 140K set, prompts are CC-BY-4.0 but model outputs fall under each provider's terms. Train on prompts and votes, never on outputs. [read] |
| The LiteLLM price file is the right live price source | Usable, but it needs cleaning. 76 direct-provider chat entries are past their own deprecation date. [measured] |

### Missing

- **Strong simple baselines.** The review omits the best single model, a random mix, and a fixed table of one model per task type.
  - LLMRouterBench reports that several routers, including a commercial one, do not beat the best single model. [read]
  - A 2026 paper improved 21 of 29 improvable questions with a fixed task table alone. It had no holdout set. [read]
- **Statistical power.** A sample of 100–150 graded queries has a margin of about ±8 to ±10 points, so it cannot confirm a 1% loss limit. That needs roughly 2,500 to 15,500 paired comparisons, depending on variance. [measured]
- **Hidden reasoning tokens.** Reasoning models bill for tokens that the arena data does not appear to count, so their cost would be understated.
- **Sections 7–13.** The document stops at the evaluation plan. The 74/100 score has no breakdown, and there is no architecture, roadmap or source list.

### Remove

- **ETT transformer data.** It is unrelated to LLM routing.
- **Multi-tier cascade with JSON retries.** No real dataset here can evaluate it.
- **RouterArena as training data.** Its rules ban training or tuning on it. [read]

### Confirmed

- LiteLLM's WildChat result: 64.9% cheaper, quality "not measured". [read]
- LiteLLM's production result: 51.1% saved over 272,876 requests. [read]
- ETT-large and ETT-full were never released. [read]
- **Not confirmed:** the Azure, Bedrock and Not Diamond prices. Do not quote them until checked.

## 3. What the real data showed

Quick probe on arena-human-preference-140k: 135,634 real human votes, April to July 2025.

**Prompt text adds almost nothing.** Task: predict whether the cheap model wins or ties against a frontier model. Five folds, with identical prompts kept together.

| Inputs | AUC (0.5 = coin flip) |
|---|---|
| Which two models are compared | 0.632 (0.623–0.640) |
| Plus prompt length, code and math flags | 0.635 (0.626–0.643) |
| Plus prompt words (TF-IDF) | 0.633 (0.624–0.642) |

**Price is not quality.** Gemini 2.5 Flash ($0.30 in / $2.50 out per 1M tokens) against pricier models:

| Opponent | In / out price | Flash score (50% = equal) |
|---|---|---|
| Claude Sonnet 4 | $3 / $15 | 67% ± 5 |
| Claude Opus 4 | $15 / $75 | 58% ± 5 |
| o3 | $2 / $8 | 46% ± 5 |
| Gemini 2.5 Pro | $1.25 / $10 | 37% ± 5 |

Savings against Opus 4 would look huge, and mostly reflect a poor default model rather than smart routing.

**Prices and models change fast.** Between 2 June and 28 December 2026, 107 of 260 direct-provider chat models left the LiteLLM price file, 132 were added and 23 changed price. (Correction: many of the 107 were bulk clean-ups of old rows, not retirements. See `PROGRESS.md`.) gpt-oss-120b input went from $0.15 to $0.33 on Groq.

**Limits of this probe:** it used simple text features, not embeddings; arena voters are not enterprise users; the models are from 2025. Milestone 2 repeats the test with embeddings before anything depends on it.

## 4. Datasets

All are real, free, and downloadable without an access request.

| Dataset | Publisher | Size | License | Role |
|---|---|---|---|---|
| WildChat-4.8M | Allen Institute for AI | 3,199,860 real ChatGPT conversations, 15.3 GB | ODC-BY | Real traffic mix |
| arena-human-preference-140k | LMArena | 135,634 real human votes, 1.6 GB | Prompts CC-BY-4.0; outputs under provider terms | Quality labels |
| arena-human-preference-55k | LMArena | About 57,000 votes, 0.18 GB | Apache-2.0 | Older period, to test ageing |
| LiteLLM price file and its git history | BerriAI | About 7,900 current entries | Confirm in M1 | Real price changes |

**Excluded from the main results** under your real-world rule:

- `gpt4_judge_battles`: labels come from GPT-4, not people.
- LLMRouterBench and RouterArena: exam-style questions, not real traffic.

**Known gap:** no open dataset contains enterprise traffic. WildChat is the closest large public stand-in, and the project must say so.

## 5. Method

1. **Quality:** estimate each model's strength from human votes, overall and per segment (code, math, creative, other, language). Shrink small segments toward the overall value.
2. **Cost:** real token counts multiplied by the price on a given date. Show a sensitivity range for hidden reasoning tokens.
3. **Policies, simplest first:**
   1. Always the cheapest model
   2. Always the most expensive model
   3. Best single model for the budget
   4. Random mix of two models
   5. Prompt-length rule
   6. Fixed table of one model per segment
   7. RouteLLM's released BERT router (needs no OpenAI key)
   8. Embedding plus logistic regression router
4. **Traffic weighting:** apply the WildChat segment mix, so results reflect real usage rather than arena voters.
5. **Shelf-life test, the main contribution:** freeze each policy, replay real monthly prices and model removals, and measure how fast it falls behind a re-tuned policy. My searches found no published study of this. That is not proof that none exists.

**Main metric:** cost saved against the **best single model**, with the 95% upper bound on quality loss at or below a chosen limit. The default limit is 2 points, and 1 point is reported where the data supports it.

**Validation:** train on earlier votes and test on later ones. Keep each user session and each duplicate prompt on one side of the split.

## 6. Build plan

Each milestone ends with a commit and an updated `PROGRESS.md`, so work can resume after any interruption.

| # | Deliverable | Exit check |
|---|---|---|
| M0 | Repo access, required skills, Python project, tests running | Tests pass from a clean clone |
| M1 | Data loaders with schema, duplicate and license checks; monthly price table | Row counts match the publishers; every exclusion is logged |
| M2 | Quality and cost estimates, policies 1–6, embedding signal test | **Go/no-go gate, below** |
| M3 | Policies 7–8, confidence intervals, WildChat weighting | Results reproduce with one command |
| M4 | Shelf-life replay across real price history | Regret-over-time results with intervals |
| M5 | Small API (`/recommend`, `/health`) and a results page | Works end to end at a real URL |
| M6 | README, limitations, final report | A new user can reproduce the headline result |

**M2 gate:** does the embedding router beat the fixed segment table on later, unseen votes, with a 95% interval that excludes zero?

- **Yes:** build policy 8 fully in M3.
- **No:** drop it and report "a fixed table is enough". The project still stands, because the auditor and the shelf-life test do not need a learned router.

**Structure:** one Python package (`data`, `quality`, `cost`, `policies`, `replay`, `api`), DuckDB for the large files, scikit-learn for models. No GPU, vector database, Kubernetes or paid API is needed.

**Optional later:** a live test on current models. It needs an API key and a spending cap from you. It would be a smoke test, not proof of quality.

## 7. Risks

| Risk | Response |
|---|---|
| Human votes reward style and length | Report results with and without a length and formatting adjustment |
| 2025 votes do not describe late-2026 models | Never claim quality for models without votes; use price replay only for the ageing question |
| Arena voters differ from enterprise users | Reweight by WildChat mix, show results per segment, state the limit |
| No savings against the best single model | Publish it. "You do not need a router" is a useful answer |

## 8. Scorecard

These scores are my judgement, using your reviewer framework's weights.

| Dimension | Weight | Original | Redesign | Main reason for the change |
|---|---:|---:|---:|---|
| Problem importance and clarity | 10 | 8 | 8 | Same real problem |
| Differentiation | 10 | 3 | 7 | Original gap closed; shelf life looks open |
| Dataset suitability | 15 | 7 | 9 | Real votes at usable scale |
| ML justification | 10 | 4 | 6 | ML must now earn its place at the M2 gate |
| Technical depth | 10 | 6 | 7 | Adds statistics and time replay |
| Feasibility | 15 | 7 | 8 | No paid API needed |
| Evaluation quality | 10 | 4 | 8 | Strong baselines, enough samples |
| Real-world usefulness | 10 | 7 | 8 | Answers the buyer's actual question |
| Portfolio signal | 10 | 5 | 8 | Stands apart from 51 leaderboard entries |
| **Total** | **100** | **58** | **77.5** | |

## 9. Sources

- MultiTurnRoute: https://arxiv.org/abs/2611.10848 and https://github.com/loopleap-lab/MultiTurnRoute
- LLMRouterBench: https://arxiv.org/abs/2601.07206 and https://github.com/ynulihao/LLMRouterBench
- Most of the LLM Routing Gap Is Task Type: https://arxiv.org/abs/2608.23023
- RouterArena: https://github.com/RouteWorks/RouterArena
- RouteLLM: https://github.com/lm-sys/RouteLLM
- LiteLLM benchmarks: https://docs.litellm.ai/docs/auto_router/benchmarks
- LiteLLM production savings: https://docs.litellm.ai/blog/auto-router-production-savings
- LiteLLM price file: https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json
- WildChat-4.8M: https://huggingface.co/datasets/allenai/WildChat-4.8M
- Arena 140K: https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k
- Arena 55K: https://huggingface.co/datasets/lmarena-ai/arena-human-preference-55k
- ETT: https://github.com/zhouhaoyi/ETDataset
