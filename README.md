# LLM-cost: does routing between language models pay off?

Companies pay for many language models. A router sends each prompt to the cheapest model that is good enough. This
project tests that idea on real data, and predicts two things before any answer exists: which of two models a person
will prefer, and how many tokens each will write.

It needs no API key and no GPU. The data are 135,624 human votes, 3,199,860 real chats and 21 dated price lists.

**Live:** [dashboard](https://llm-costs.streamlit.app/) · [API docs](https://llm-cost-api-15qo.onrender.com/docs). The free API
sleeps when idle, and its first call then takes about a minute.

## Answer

Pick a better default model first. Routing on top of it adds a small saving, and a router must be re-tuned often.
Results are for 2025 models.

**Routing audit**

- **The default model matters most.** Quality differs by up to 29 points between single models. Gemini 2.5 Pro beat
  Claude Opus 4 by 17 points [15.0, 18.2] at 23% lower cost.
- **Routing saves a little, safely, on arena traffic only.** The best setting saves 16% and loses 0.7 points
  [-0.1, 1.5]. It is a rule that looks only at prompt cost. Reweighted to WildChat traffic, none of the 24 settings
  kept its loss within 2 points at 95% confidence (2 do with no hidden tokens, 1 at five times).
- **Version 1's learned router failed its test.** Against a simple table of prompt types it gained 0.13 points
  [-1.65, 1.98] on later votes, and it fails in all three hidden-token cases.
- **RouteLLM's released router was not shown to beat a coin flip** between the same two models: 0.94 points
  [-0.41, 2.45] at an even split.
- **Hidden reasoning tokens change the picture.** With the best estimate, 1 of 24 router settings clearly beats
  mixing models at random. With no hidden tokens 7 do, and with five times the visible tokens 15 do. Measure this
  ratio on your own bills before you decide.
- **A router ages fast.** By published ratings, a router set up once falls from 2.9 to 11.1 points behind the best model
  on sale after 12 months. Re-tuned every month, it stays at 3.6.
- **Retirement ends a policy, not price changes.** Between September 2025 and December 2026, 20 of 34 models retired
  and 10 changed price. Keeping stale prices never cost more than 0.6% of spend, even at the top of the interval.

**New prediction models, tested on 40,688 later votes**

- **Preference: better, by a small margin.** A blend of five models reaches ROC-AUC 0.690, against 0.681 for the best
  baseline. Log loss falls by 0.0029 [0.0022, 0.0037]. The gain is largest, 0.0075 [0.0052, 0.0095], when one of the two
  models was never seen in training, partly because its win rates update daily. Votes are noisy, which limits every
  model.
- **Answer length: much better.** LightGBM explains 51% of the variance in log tokens, against 17% for averages by model
  and prompt type. The meaning of the prompt matters most.
- **Routing with both: not proven better.** Net utility changes by 0.46 points [-1.35, 2.17] against a simple table of
  prompt types. By the rule fixed in advance, live recommendations keep the simple table.

Brackets hold 95% intervals. [docs/REPORT.md](docs/REPORT.md) has every number of the model comparison. `docs/index.html`
has the full routing audit, with switches for traffic mix and hidden tokens. Both are written by the pipeline, and
neither is a live service.

## Run it

Needs Python 3.12 or later, [uv](https://docs.astral.sh/uv/), git, curl and about 5 GB of free disk space.

```bash
uv sync
uv run streamlit run streamlit_app.py          # dashboard, http://localhost:8501
uv run uvicorn api.main:app --no-access-log    # API, http://localhost:8000/docs
uv run pytest -q                               # tests
uv run python -m src.pipeline                  # rebuild every result from the raw data
```

The dashboard and the API work straight after `uv sync`, because `artifacts/` holds the trained models and results.
Only the embedding model (118 MB) is downloaded, on the first live prediction.

The pipeline downloads what is missing and keeps finished tuning files. `--retune` repeats the hyperparameter search,
and `--from fit` starts at a later step. A full run without a new search took about 75 minutes: 39 for the audit and
diagnostics on 2 CPU cores, and 36 for the models on 4.

## Dashboard

| Page | Shows |
|---|---|
| Overview | The answers, by rules fixed in advance |
| Data | Raw against cleaned rows, missing values, outliers, splits, drift |
| Explore | Histogram, density, box and violin plots with log scale and filters; correlation; pair plot; PCA and t-SNE |
| Compare models | Metrics, training time and speed; ROC, precision-recall, calibration, gains and lift; ablation; tuning history |
| Errors | Confusion matrix with a threshold slider; residuals and Q-Q plot; results by segment; worst clusters |
| Explain | SHAP summary, dependence and single predictions; permutation importance |
| Router | Routing results, hidden-token scenarios, shelf life, retirements |
| What-if | Your own prompt: live prediction, interval, reasons, recommended model |

It uses standard Streamlit and Plotly parts and no custom styling. Each page is one short file in `app/`, and none
contains modelling code.

## API

```bash
curl -s localhost:8000/recommend -H 'content-type: application/json' \
  -d '{"prompt": "Write a Python function that merges two sorted lists.", "max_loss": 5}'
```

| Endpoint | Input | Output |
|---|---|---|
| `GET /health` | None | Status, router in use, known models |
| `POST /predict` | `prompt`, `model_a`, `model_b` | Chance that A wins with a 90% interval, tokens and cost for both, reasons |
| `POST /recommend` | `prompt`, `max_loss` in points, `pool` (`2025` or `2026`) | Model to use, saving, ranked candidates |

`turns` and `input_tokens` are optional. Prompts are not stored or logged. The API has no login and no rate limit, so
put it behind your own gateway before you send it private prompts.

The `2025` pool is tested on votes. The `2026` pool covers models on sale on 28 December 2026. It rests on LMArena's
published ratings and has not been tested on votes.

## Deploy

**Dashboard on Streamlit Community Cloud:** sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub,
choose **Create app**, pick this repository, and set the main file to `streamlit_app.py`. Choose Python 3.12 or later
under advanced settings.

**API on Render:** in the [Render dashboard](https://dashboard.render.com), choose **New**, then **Blueprint**, and
pick this repository. `render.yaml` does the rest. Under the limits of its free plan (512 MB, 0.1 CPU) the
container was ready in 28 s and answered in about 0.2 s. It used at most 437 MB in a load test. Free services sleep
when idle, so a first call takes longer.

**API anywhere else:**

```bash
docker build -t llm-cost .
```

```bash
docker run -p 8000:8000 llm-cost
```

## Data and credits

| Dataset | Publisher | Used here | License |
|---|---|---|---|
| [arena-human-preference-140k](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k) | LMArena | 135,624 of 135,634 human votes; 10 dropped because a model played itself | Prompts CC-BY-4.0; model outputs under each provider's terms, so outputs are measured but never stored |
| [leaderboard-dataset](https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset) | LMArena | Published ratings, September 2025 to December 2026 | CC-BY-4.0 |
| [WildChat-4.8M](https://huggingface.co/datasets/allenai/WildChat-4.8M) | Allen Institute for AI | All 3,199,860 conversations, for the traffic mix and drift | ODC-BY |
| [LiteLLM price file](https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json) | BerriAI | Dated snapshots from its git history | MIT |
| [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) | intfloat | Prompt embeddings, 8-bit version | MIT |

The code is under the [MIT license](LICENSE). That license does not cover the datasets above, which keep their own
terms. The pipeline reads each license from its source and records it in `artifacts/diagnostics/licenses.json`.

## How it works

**Models**

1. **Split by time.** The last 30% of votes are the test period. Three rolling folds inside the first 70% choose
   settings and winners. Votes that share a session or a prompt never sit on both sides.
2. **Inputs known before the answer:** prompt shape, type, meaning and time, model history, prices. A model's history
   uses votes from earlier days only, and tests check this.
3. **Five families for each task:** linear, LightGBM, XGBoost, CatBoost and a neural network, tuned with Optuna and
   compared with simple baselines. Swapping models A and B always gives the opposite prediction.
4. **Rules first.** What counts as "better" was written down before any of these models was trained. See
   `PROGRESS.md`.

**Routing audit**

1. **Votes as an experiment.** Within a week, the arena assigns models close to at random. So the votes where a
   policy's choice happened to play are a fair sample of how that policy would do.
2. **Quality.** Each policy is scored as if it were one more player. Quality loss is 50 minus its expected win rate
   against the best single model, in points.
3. **Cost.** Real token counts times the price on 1 September 2025, plus an allowance for hidden reasoning tokens.
4. **Intervals.** 1,000 bootstrap draws over groups of votes that share a session or a prompt.
5. **Shelf life.** Policies are frozen at each month and replayed against later prices, retirements and new models.

| Path | Purpose |
|---|---|
| `config.yaml` | Every setting: splits, inputs, search ranges, limits, seed |
| `src/data/` | Downloads, checks, prices, ratings, data diagnostics |
| `src/features/` | Prompt type, embeddings, history and all model inputs |
| `src/models/` | Model families, tuning, final fit, export |
| `src/evaluation/` | Metrics, ablation, SHAP, error analysis, routing audit, reports |
| `src/serve.py` | The one prediction function behind the API and the dashboard |
| `src/pipeline.py` | Runs every step in order |
| `api/`, `app/` | HTTP API and dashboard pages |
| `artifacts/`, `results/` | Stored results of the models and of the routing audit |

Two inputs are committed so you do not have to rebuild them:

- `data/prices.csv`: rebuild with `uv run python -c "from src.data import sources; sources.build_prices()"`
- `results/routellm_scores.npy`: rebuild with `uv run scripts/routellm_scores.py` (needs torch, about 30 CPU-minutes)

## Limits

- **2025 models.** Votes end in July 2025. The 2026 recommendations rest on ratings alone, and assume all models write
  equally long answers.
- **The test period is not untouched.** The routing audit had already used it before the new models were built.
- **Not enterprise traffic.** No open dataset has it. WildChat is the closest large public stand-in, and its prompts
  differ clearly from arena prompts.
- **Preference is not correctness.** Voters also reward style and length.
- **Hidden tokens are partly assumed.** Measured for three models, set to 3 times the visible tokens for other
  reasoning models. The 5 times case also replaces the measured values, so read it as an upper bound.
- **The 16% saving is slightly optimistic.** It is the best of many settings, picked on the same votes that score it.
  Intervals also treat the trained policies as fixed.
- **RouteLLM ran in a reduced form:** 8-bit weights and the first 256 tokens of each prompt.
- **The prompt-type classifier is modest** (74% agreement with the published tags).
- **The live prompt-type detector differs from the audit's** on 16% of votes. The simple table does as well with either.
- **The length models stopped at their cap of 1,500 trees.** A longer search might do slightly better.
- **Live embeddings differ slightly from training ones** (mean cosine similarity 0.996), because 8-bit models depend
  on what else is in the batch. They can also round differently on another processor: one test prompt scored 57.8% on the
  live apps and 57.4% on the build machine.
- **Model matching is by name.** 170 of 437 rated models had no certain price match and are left out, not guessed.
  `artifacts/current_excluded.json` lists them.
- **Whether a 2026 model bills hidden tokens is read from its name** (for example "thinking" or "high"), so some costs in
  that pool are too high or too low.

`PROGRESS.md` holds the rules fixed before results were seen, and every change made afterwards. `PLAN.md` is the
original review and plan.
