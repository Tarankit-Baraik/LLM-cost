# LLM routing audit

Does routing prompts between LLMs save money, or do you only need a better default model? This project answers that
with real human votes, real chat traffic and real price history. It needs no API key and no GPU.

## Answer

Pick a better default model first. Results are for 2025 models, scored on 72,691 votes.

- **The default model matters most.** Quality differs by up to 29 points between single models. Gemini 2.5 Pro beat
  Claude Opus 4 by 17 points [15.0, 18.2] at 23% lower cost.
- **Routing saves a little, safely, on arena traffic only.** The best setting saves 16% and loses 0.7 points
  [-0.1, 1.5]. It is a rule that looks only at prompt cost. Reweighted to WildChat traffic, none of the 24 settings
  kept its loss within 2 points at 95% confidence (2 do with no hidden tokens, 1 at five times).
- **The learned router failed its test.** Against a simple table of prompt types it gained 0.13 points [-1.65, 1.98]
  on later votes. The pass rule was fixed before the results were seen.
- **RouteLLM's released router was not shown to beat a coin flip** between the same two models: 0.94 points
  [-0.41, 2.45] at an even split.
- **Hidden reasoning tokens change the picture.** With the best estimate, 1 of 24 router settings clearly beats
  mixing models at random. With no hidden tokens 7 do, and with five times the visible tokens 15 do. The learned
  router fails its test in all three cases. Measure this ratio on your own bills before you decide.
- **Retirement ends a policy, not price changes.** Between September 2025 and December 2026, 20 of 34 models retired
  and 10 changed price. Keeping stale prices never cost more than 0.6% of spend, even at the top of the interval.

Brackets hold 95% intervals. `docs/index.html` shows every result, with switches for traffic mix and hidden tokens.
It is a static file written by the pipeline, not a live service.

## Run it

Needs Python 3.11 or later, [uv](https://docs.astral.sh/uv/), git, curl and about 5 GB of free disk space.

```bash
uv sync
uv run pytest -q
uv run python -m routing_audit.audit    # downloads data, scores every policy
uv run python -m routing_audit.replay   # replays prices and retirements
uv run python -m routing_audit.report   # writes docs/index.html
```

On 4 CPU cores, embedding the prompts takes about 5 minutes the first time. After that the audit takes about 4
minutes and the replay under 1. The WildChat step downloads 15 GB in pieces and keeps only the first prompt of each
conversation. It is skipped while `results/wildchat_mix.csv` exists.

Two inputs are committed so you do not have to rebuild them:

- `data/prices.csv`: rebuild with `uv run python -c "from routing_audit import data; data.build_prices()"`
- `results/routellm_scores.npy`: rebuild with `uv run scripts/routellm_scores.py` (needs torch, about 30 CPU-minutes)

## Data

| Dataset | Publisher | Used here | License |
|---|---|---|---|
| [arena-human-preference-140k](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k) | LMArena | 135,624 of 135,634 human votes; 10 dropped because a model played itself | Prompts CC-BY-4.0; model outputs under each provider's terms, so outputs are never stored or used |
| [WildChat-4.8M](https://huggingface.co/datasets/allenai/WildChat-4.8M) | Allen Institute for AI | All 3,199,860 conversations, for the traffic mix | ODC-BY |
| [LiteLLM price file](https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json) | BerriAI | 21 dated snapshots from its git history | MIT |

## How it works

1. **Votes as an experiment.** Within a week, the arena assigns models close to at random. So the votes where a
   policy's choice happened to play are a fair sample of how that policy would do.
2. **Quality.** Each policy is scored as if it were one more player. Quality loss is 50 minus its expected win rate
   against the best single model, in points.
3. **Cost.** Real token counts times the price on 1 September 2025, plus an allowance for hidden reasoning tokens.
4. **Intervals.** 1,000 bootstrap draws over groups of votes that share a session or a prompt.
5. **Shelf life.** Policies are frozen at each month and replayed against later prices and retirement dates.

| File | Purpose |
|---|---|
| `routing_audit/data.py` | Downloads, checks, vote table, price history |
| `routing_audit/segments.py` | Prompt type from the prompt text alone |
| `routing_audit/quality.py` | Embeddings and the vote model |
| `routing_audit/policies.py` | Routing rules and the evaluator |
| `routing_audit/audit.py` | Runs every policy on later and cross-fitted votes |
| `routing_audit/replay.py` | Shelf-life replay |
| `routing_audit/report.py` | Builds the results page |
| `routing_audit/catalog.csv` | Model, price source and hidden-token ratio |

## Limits

- **2025 models.** Votes end in July 2025. Nothing here says how newer models compare.
- **Not enterprise traffic.** No open dataset has it. WildChat is the closest large public stand-in.
- **Preference is not correctness.** Voters also reward style and length.
- **Hidden tokens are partly assumed.** Measured for three models, set to 3 times the visible tokens for other
  reasoning models. The 5 times case also replaces the measured values, so read it as an upper bound.
- **The 16% saving is slightly optimistic.** It is the best of many settings, picked on the same votes that score it.
  Intervals also treat the trained policies as fixed.
- **RouteLLM ran in a reduced form:** 8-bit weights and the first 256 tokens of each prompt.
- **The prompt-type classifier is modest** (74% agreement with the published tags), which may hold back the
  prompt-type table.
- **The learned router is simple:** 32 embedding directions and a linear model. A fine-tuned encoder was not tried.
- **Shelf life uses a fixed set of models.** It cannot see gains from later releases. Dates come from LiteLLM's
  published deprecation field; where none exists, a deleted row counts as retirement (one model).

`PROGRESS.md` holds the rules fixed before results were seen, and every change made afterwards. `PLAN.md` is the
original review and plan.
