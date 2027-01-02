# LLM-cost: does routing between language models pay off?

Companies pay for many language models. A router sends each prompt to the cheapest model that is good enough. This
project tests that idea on real data, and predicts two things before any answer exists: which of two models a person
will prefer, and how many tokens each will write.

It needs no API key and no GPU. The data are 135,624 human votes, 3,199,860 real chats and 21 dated price lists.

**Live:** [website](https://llm-costs.streamlit.app/) · [API docs](https://llm-cost-api-15qo.onrender.com/docs). The free API
sleeps when idle, and its first call then takes about a minute. Every call except `/health` needs a key.

## Answer

Pick a better default model first. Routing on top of it adds a small saving, and a router must be re-tuned often.
Results are for 2025 models, except the last part.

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

**Models of 2026, tested on 1,567 newer votes**

- **Published ratings carry over.** Ratings from before the votes beat a coin flip by 0.025 log loss [0.019, 0.031], with an
  AUC of 0.654. The rules were fixed before any winner was read.
- **They understate the gaps.** On these votes, real gaps were 2.3 times as large as the ratings say [1.9, 2.7].
- **The promised quality limit is not shown to hold.** At 5 points, the picked model did 2.1 points better than the best-rated
  one, but the interval reaches 7.6 points worse. At 8 points, the pick lost 14.9 points [3.6, 24.4], not the 5.2 its rating
  promised. Test a cheaper model on your own traffic before you switch.

**What voters reward, and what drives the bill** (described after the main analysis, with no rule fixed in advance)

- **Longer answers win.** The longer of two answers wins 58.6% of the time [58.4, 58.8], and 68.1% [67.4, 68.9] when it is over
  five times as long. Part of that is real skill: beyond what the two models' strengths explain, the gain is 3.9 and 9.1 points.
  Leading with the left answer changes little: it wins 49.5% [49.3, 49.8].
- **A few long answers drive the bill.** The longest tenth of answers holds 39% of all output tokens. Code is 21% of votes and 27%
  of tokens.
- **The same quality got 97% cheaper.** The quality of September 2025's best model cost $12.85 per 1,000 answers then and $0.43 in
  December 2026, by published ratings and list prices.
- **The model knows when it is sure.** When it gives one side 75 to 80%, that side wins 86% of decided votes.
- **More votes would help a little.** Going from half to all training votes still lowers the error, in small steps.

Brackets hold 95% intervals. [docs/REPORT.md](docs/REPORT.md) has every number of the model comparison. `docs/index.html`
has the full routing audit, with switches for traffic mix and hidden tokens. Both are written by the pipeline, and
neither is a live service.

## Run it

Needs Python 3.12 or later, [uv](https://docs.astral.sh/uv/), git, curl and about 5 GB of free disk space.

```bash
uv sync
uv run streamlit run streamlit_app.py          # website, http://localhost:8501
API_KEYS=my-key uv run uvicorn api.main:app --no-access-log    # API, http://localhost:8000/docs
uv run pytest -q                               # tests
uv run python -m src.pipeline                  # rebuild every result from the raw data
```

The website and the API work straight after `uv sync`, because `artifacts/` holds the trained models and results.
Only the embedding model (118 MB) is downloaded, on the first live prediction.

The pipeline downloads what is missing and keeps finished tuning files. `--retune` repeats the hyperparameter search,
and `--from fit` starts at a later step. A full run without a new search took about 75 minutes: 39 for the audit and
diagnostics on 2 CPU cores, and 36 for the models on 4.

## Website

| Page | Shows |
|---|---|
| Home | Nine short answers. Open one to see the reason and a chart |
| Try it | Your own prompt: live prediction, interval, reasons, recommended model |
| Routing | Cost and quality, by prompt type, and how policies age; hidden-token and traffic scenarios; what it means for your monthly bill |
| Models today | Quality against price for the models of 2026, the falling price of quality, the vote test of the ratings |
| Predictions | Model comparison, curves, ablation, learning curve and tuning; errors by threshold and segment; SHAP and single predictions |
| Data | Voter preferences and token use; histogram, density, box and violin plots, correlation, pair plot, PCA, t-SNE and UMAP; cleaning, splits and drift; methodology and limitations |

Headlines and main charts are open, and details sit behind a click. It has a dark and a light theme, works on phones and with a
keyboard, and every table downloads as CSV.

`streamlit_app.py` hosts it in one Streamlit component. `web/` holds the pages in plain JavaScript and CSS, with no build step and no
library. `src/site.py` packs the stored results into `static/data/` (2.7 MB), and a page loads only its own part. Python runs only for
live predictions. To click every control on every page (needs Node and Playwright):

```bash
node scripts/click_through.js http://localhost:8501 390
```

## API

```bash
curl -s localhost:8000/recommend -H 'X-API-Key: my-key' -H 'content-type: application/json' \
  -d '{"prompt": "Write a Python function that merges two sorted lists.", "max_loss": 5}'
```

| Endpoint | Input | Output |
|---|---|---|
| `GET /health` | None, no key | Status, router in use, known models |
| `GET /metrics` | None | Requests, errors, speed, and drift of the prompts against the training data, since the last start |
| `POST /predict` | `prompt`, `model_a`, `model_b` | Chance that A wins with a 90% interval, tokens and cost for both, reasons |
| `POST /recommend` | `prompt`, `max_loss` in points, `pool` (`2025` or `2026`) | Model to use, saving, ranked candidates |

`turns` and `input_tokens` are optional. Prompts are not stored or logged.

**Keys:** the server reads them from the `API_KEYS` environment variable, separated by commas. Without one it refuses every
call. A missing or wrong key gets status 401. **Limits:** 30 calls per minute and 2,000 per day for each key; above that, status
429 says how long to wait. `config.yaml` sets both. [SECURITY.md](SECURITY.md) has the security review and the accepted risks.

The `2025` pool is tested on votes. The `2026` pool covers models on sale now and rests on LMArena's published ratings. Each
answer states the date of its ratings and prices.

## Check it on your own traffic

```bash
uv run python -m src.own_traffic your_log.csv
```

The log is a CSV, JSONL or Parquet file with one row per answer: `prompt`, `model` and `output_tokens`, and if you have them
`billed_output_tokens`, `input_tokens` and `turns`. The check runs on your machine, sends nothing anywhere and prints totals
only:

- how far your prompts differ from the training data;
- how many hidden tokens each model really bills;
- how long your answers are, against the length assumed here;
- what the recommended models would cost and change in quality, against the models you use now.

## Automation

Three workflows run on GitHub. GitHub e-mails you when a scheduled one fails, and that is the alert.

| Workflow | When | Does |
|---|---|---|
| Tests | Every push, every Monday | All tests on Python 3.12 and 3.13, every control of the website in a real browser, a scan of the code and of all packages |
| Live check | Every day | Both sites are up, and the API refuses strangers. With a key also: speed, errors and drift |
| Monthly refresh | The 3rd of each month | New ratings and prices for models on sale now, on a branch, with an issue that lists the changes. Nothing goes live until you merge it |

For the full live check, save the API key on GitHub under **Settings**, **Secrets and variables**, **Actions**, with the name
`LIVE_API_KEY`. GitHub pauses scheduled workflows after 60 days without a commit. On the free plan `/metrics` starts again at
zero each time the service sleeps, so drift, which needs 200 prompts, only shows under steady use.

## Deploy

**Website on Streamlit Community Cloud:** sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub,
choose **Create app**, pick this repository, and set the main file to `streamlit_app.py`. Choose Python 3.12 or later
under advanced settings.

**API on Render:** in the [Render dashboard](https://dashboard.render.com), choose **New**, then **Blueprint**, and
pick this repository. `render.yaml` does the rest and creates a random key, which you find in the service under
**Environment**, `API_KEYS`. Under the limits of its free plan (512 MB, 0.1 CPU) the container was ready in 30 s and answered
in about 0.2 s. With 40 calls at once it used at most 439 MB. Free services sleep when idle, so a first call takes longer.

**API anywhere else:**

```bash
docker build -t llm-cost .
```

```bash
docker run -p 8000:8000 -e API_KEYS=my-key llm-cost
```

## Data and credits

| Dataset | Publisher | Used here | License |
|---|---|---|---|
| [arena-human-preference-140k](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k) | LMArena | 135,624 of 135,634 human votes; 10 dropped because a model played itself | Prompts CC-BY-4.0; model outputs under each provider's terms, so outputs are measured but never stored |
| [leaderboard-dataset](https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset) | LMArena | Published ratings, September 2025 to December 2026 | CC-BY-4.0 |
| [arena-webdev-preferences](https://huggingface.co/datasets/lmarena-ai/arena-webdev-preferences) | LMArena | 6,390 votes of July 2026, to test the 2026 recommendations | CC-BY-4.0 |
| [WildChat-4.8M](https://huggingface.co/datasets/allenai/WildChat-4.8M) | Allen Institute for AI | All 3,199,860 conversations, for the traffic mix and drift | ODC-BY |
| [LiteLLM price file](https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json) | BerriAI | Dated snapshots from its git history | MIT |
| [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) | intfloat | Prompt embeddings, 8-bit version | MIT |

The code is under the [MIT license](LICENSE). That license does not cover the datasets above, which keep their own
terms. The pipeline reads each license from its source and records it in `artifacts/diagnostics/licenses.json`. The website's font,
[Mona Sans](https://github.com/github/mona-sans), is under the SIL Open Font License, a copy of which is in `static/fonts/`.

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
| `src/serve.py` | The one prediction function behind the API and the website |
| `src/site.py`, `static/` | Packs the stored results for the website; the packed files and the font |
| `src/pipeline.py`, `src/refresh.py` | Runs every step in order; updates only the 2026 ratings and prices |
| `src/own_traffic.py`, `src/traffic.py` | The check on your own log; drift of prompts |
| `api/` | HTTP API with login and limits |
| `streamlit_app.py`, `web/` | The website: its host, and its pages, charts and styles |
| `.github/workflows/` | Tests, live check, monthly refresh |
| `artifacts/`, `results/` | Stored results of the models and of the routing audit |

Four inputs are committed so you do not have to rebuild them:

- `artifacts/umap.parquet`: rebuild with `uv run scripts/umap_points.py` after the diagnostics step
- `data/price_snapshots.csv`: the price list used for each month; `src/refresh.py` adds to it
- `data/prices.csv`: rebuild with `uv run python -c "from src.data import sources; sources.build_prices()"`
- `results/routellm_scores.npy`: rebuild with `uv run scripts/routellm_scores.py` (needs torch, about 30 CPU-minutes)

## Limits

- **2025 models.** The main votes end in July 2025. The 2026 recommendations rest on ratings, and assume all models write
  equally long answers. Their vote test covers one month and one kind of task, building websites, and nobody knows how those
  votes were selected.
- **The test period is not untouched.** The routing audit had already used it before the new models were built.
- **Not enterprise traffic.** No open dataset has it. WildChat is the closest large public stand-in, and its prompts
  differ clearly from arena prompts.
- **Preference is not correctness.** Voters also reward style and length.
- **Hidden tokens are partly assumed.** Measured for three models, set to 3 times the visible tokens for other
  reasoning models. The 5 times case also replaces the measured values, so read it as an upper bound for
  2025 models. Some models of 2026 think far longer: in 900 real sessions of the open
  [agent-arena-10k](https://huggingface.co/datasets/lmarena-ai/agent-arena-10k) data (CC-BY-4.0), 12 of the 19 models with
  readable reasoning wrote more than 3 characters in total per visible one, and the highest wrote 24. Set `hidden_ratio` from
  your own bills.
- **The 16% saving is slightly optimistic.** It is the best of many settings, picked on the same votes that score it.
  Intervals also treat the trained policies as fixed.
- **RouteLLM ran in a reduced form:** 8-bit weights and the first 256 tokens of each prompt.
- **The prompt-type classifier is modest** (74% agreement with the published tags).
- **The live prompt-type detector differs from the audit's** on 16% of votes. The simple table does as well with either.
- **The length models stopped at their cap of 1,500 trees.** A longer search might do slightly better.
- **Live embeddings differ slightly from training ones** (mean cosine similarity 0.996), because 8-bit models depend
  on what else is in the batch. They can also round differently on another processor: one test prompt scored 57.8% on the
  live apps and 57.4% on the build machine.
- **Model matching is by name.** 170 of 436 rated models had no certain price match and are left out, not guessed.
  `artifacts/current_excluded.json` lists them.
- **Whether a 2026 model bills hidden tokens is read from its name** (for example "thinking" or "high"), so some costs in
  that pool are too high or too low.

- **The findings about voters, spending and training size came last.** They describe the data. No rule was fixed for them in advance,
  and a longer answer winning more often does not prove that length is the cause.

`PROGRESS.md` holds the rules fixed before results were seen, and every change made afterwards. `PLAN.md` is the
original review and plan.
