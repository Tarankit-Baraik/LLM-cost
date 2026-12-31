"""Writes docs/REPORT.md. Every number and every verdict comes from artifacts/ and results/."""
import json

import pandas as pd

from ..config import ARTIFACTS, CATALOG, CFG, RESULTS, ROOT


def read(name, folder=ARTIFACTS):
    return json.loads((folder / name).read_text())


def table(rows, columns):
    """Markdown table. columns: {heading: function of a row}"""
    out = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    return "\n".join(out + ["| " + " | ".join(str(f(r)) for f in columns.values()) + " |" for r in rows])


def span(v, d):
    return f"{v[0]:.{d}f} [{v[1]:.{d}f}, {v[2]:.{d}f}]"


def verdict(ok):
    return "**Passed.**" if ok else "**Not passed.**"


def main():
    info, serving, router = read("run_info.json"), read("serving_info.json"), read("router.json")
    comp = {t: read(f"comparison_{t}.json") for t in ("preference", "cost")}
    row = {t: {m["model"]: m for m in c["models"]} for t, c in comp.items()}
    win = {t: row[t][c["winner"]] for t, c in comp.items()}
    ref = {t: row[t][c["reference"]] for t, c in comp.items()}
    abl, imp = read("ablation.json"), {t: read(f"importance_{t}.json") for t in comp}
    drift = pd.DataFrame(read("diagnostics/drift.json"))
    shelf = read("shelf_life_2026.json")
    sl = pd.DataFrame(shelf["rows"])
    sl = sl[sl.limit == CFG["current_models"]["main_limit"]].groupby("age")[["loss_frozen", "loss_tuned"]].mean()
    cap = CFG["models"]["max_trees"]
    capped = sum((m["params"].get("trees") or 0) > 0.99 * cap for m in read("training.json")["cost"].values())
    leaky = next(a for a in abl["preference"] if "leaky" in a["step"])
    full = [a for a in abl["preference"] if a["kind"] == "add"][-1]
    large = drift[drift.level == "large"].groupby("comparison").size().to_dict()
    cold = {s["value"]: s for s in read("slices_preference.json") if s["slice"] == "Model seen in training" and "winner_gain" in s and s["winner_gain"] is not None}
    rmain = [r for r in router["scenarios"]["main"] if r["limit"] == router["main_limit"]]
    ab = {t: "\n\n".join([table([a for a in abl[t] if a["gain"]], {
        "Change": lambda a: a["step"], "Loss": lambda a: f"{a['loss']:.4f}", "Improvement": lambda a: span(a["gain"], 5 if t == "preference" else 4)})]) for t in comp}

    new = read("votes_2026.json")
    first, last = new["checks"]["before the votes"], new["checks"]["latest"]
    at5 = next(r for r in first["limits"] if r["limit"] == CFG["current_models"]["main_limit"])
    refreshed = f"\nRatings and prices of models on sale now were refreshed on {info['refreshed']}." if "refreshed" in info else ""
    measured = (pd.read_csv(CATALOG).hidden_source == "measured").sum()

    text = f"""# Report

Written by `python -m src.pipeline` on {info['generated']}, code version `{info['code']}`
(`git rev-parse --short HEAD:src`). Do not edit: the next run replaces this file.{refreshed}
Brackets hold 95% intervals from resampling whole groups of votes.

## Summary

1. **Which answer will a person prefer?** {verdict(comp['preference']['beats_baseline'])} {win['preference']['name']} had the lowest validation loss. On {comp['preference']['test_rows']:,} later votes its
   ROC-AUC is {win['preference']['roc_auc']:.3f}, against {ref['preference']['roc_auc']:.3f} for the strongest baseline ({ref['preference']['name']}). Log loss falls by {span(win['preference']['gain_over_baseline'], 4)}.
2. **How long will the answer be?** {verdict(comp['cost']['beats_baseline'])} {win['cost']['name']} explains {100 * win['cost']['r2_log']:.0f}% of the variance in log tokens, against {100 * ref['cost']['r2_log']:.0f}% for the average by model
   and prompt type.
3. **Do the new models route better than the version 1 table?** {verdict(router['gate']['passed'])} Net utility changes by {span(router['gate']['utility_gain_points'], 2)} points.
   Live recommendations therefore use: {serving['router']}.
4. **How long does a router stay good when new models arrive?** By published ratings, a router set up once is on average {sl.loss_frozen[0]:.1f} points behind the best model at the start and
   {sl.loss_frozen[12]:.1f} points behind after 12 months. Re-tuned monthly it stays at {sl.loss_tuned[12]:.1f}.
5. **Do published ratings predict real votes on 2026 models?** {verdict(first['ratings_carry_over'])} On {first['votes']:,} website-building votes, ratings published before the votes beat a
   coin flip by {span(first['gain'], 4)} log loss. **Does the {at5['limit']}-point limit hold on those votes?** {verdict(at5['holds'])} The picked model lost {span(at5['lost'], 1)} points.

## Data

- {info['votes']:,} human votes from {info['votes_from']} to {info['votes_to']}. The last 30% by time are the test period.
- Inputs with a large shift (PSI above {CFG['diagnostics']['psi_alert']}): {', '.join(f'{v} from {k}' for k, v in large.items()) or 'none'}. Real chat traffic differs from arena prompts, so results on arena votes do
  not carry over to other traffic without a check.

## Preference models on later votes

{table(comp['preference']['models'], {"Model": lambda m: m['name'], "Validation loss": lambda m: f"{m['validation_loss']:.4f}", "Log loss": lambda m: f"{m['log_loss']:.4f}", "ROC-AUC": lambda m: f"{m['roc_auc']:.4f}", "PR-AUC": lambda m: f"{m['pr_auc']:.4f}", "F1": lambda m: f"{m['f1']:.3f}", "Calibration error": lambda m: f"{m['calibration_error']:.4f}", "Gain over baseline": lambda m: span(m['gain_over_baseline'], 4)})}

Gain is the drop in log loss against {ref['preference']['name']}. One vote is one person's taste, so even a perfect model could not come near an AUC of 1.

By model novelty, {win['preference']['name']} against the baseline: {'; '.join(f"{k.lower()}: {span(v['winner_gain'], 4)} on {v['rows']:,} votes" for k, v in cold.items())}.

## Cost models on later answers

{table(comp['cost']['models'], {"Model": lambda m: m['name'], "Validation RMSE": lambda m: f"{m['validation_loss']:.4f}", "RMSE (log)": lambda m: f"{m['rmse_log']:.4f}", "R² (log)": lambda m: f"{m['r2_log']:.3f}", "MAE, tokens": lambda m: f"{m['mae_tokens']:.0f}", "Median error": lambda m: f"{m['median_ape_pct']:.0f}%", "Error in total tokens": lambda m: f"{m['total_cost_error_pct']:+.1f}%"})}

The {serving['interval']:.0%} interval shown for a live prediction held {serving['token_interval_coverage_on_test']:.1%} of later answers.

## What the inputs add

Ablation uses LightGBM on the validation folds. "+" rows are compared with the row before, the others with the full model. Positive is better.

Preference:

{ab['preference']}

Cost (RMSE on log tokens; improvement in squared error):

{ab['cost']}

Knowing the length and formatting of the answers would cut log loss from {full['loss']:.4f} to {leaky['loss']:.4f}. That information does not exist before the answer does, so any
router benchmark that uses it is flattering itself.

Strongest inputs by SHAP, preference: {', '.join(f"`{s['feature']}`" for s in imp['preference']['shap'][:5])}. Cost: {', '.join(f"`{s['feature']}`" for s in imp['cost']['shap'][:5])}.

## Routing on later votes

Setting: {router['main_limit']} points of quality may be lost, best estimate of hidden tokens, prices of {CFG['routing']['decision_date']}.

{table(rmain, {"Router": lambda r: r['policy'], "Quality lost": lambda r: span(r['loss'], 2), "Saved": lambda r: span(r['saved_pct'], 1) + '%', "Utility against v1 table": lambda r: span(r['utility_gain_points'], 2)})}

## Models of 2026 on newer votes

{new['votes']:,} votes from {new['from']} to {new['to']} (`{new['dataset']}`), all on building websites. A vote counts when both models have a published `coding` rating.

{table([first, last], {"Ratings of": lambda c: c['ratings'], "Votes": lambda c: f"{c['votes']:,}", "Models": lambda c: c['models'], "ROC-AUC": lambda c: f"{c['auc']:.3f}", "Gain over a coin flip (log loss)": lambda c: span(c['gain'], 4), "Same with `overall` ratings": lambda c: span(c['gain_overall'], 4), "Real gap per rated gap": lambda c: span(c['slope'], 1)})}

What the recommender's rule would have picked, against the best-rated model ({first['best']}), with ratings and prices from before the votes:

{table(first['limits'], {"Limit, points": lambda r: r['limit'], "Pick": lambda r: r['pick'], "Points lost by rating": lambda r: f"{r['rating_says']:.1f}", "Points lost on votes": lambda r: span(r['lost'], 1), "Saved": lambda r: f"{r['saved_pct']:.0f}%", "Limit holds": lambda r: "yes" if r['holds'] else "not shown"})}

Ratings order the models correctly more often than not, but understate how far apart they are on this task. A real loss can be larger than the one a recommendation shows.

## Limits

- Version 1 had already used this test period, so it is not fully untouched. The rules in `PROGRESS.md` were fixed before any version 2 model was trained.
- Votes come from arena visitors in spring and summer 2025. Every voted-on model is from 2025.
- Recommendations for models on sale now rest on published ratings. They assume all models write equally long answers. The only vote-level test covers
  one month and one kind of task, and nobody knows how those votes were selected.
- Hidden reasoning tokens are measured for {measured} models and assumed for the rest. Measure them on your own bills.
- {capped} of the cost models stopped at the cap of {cap:,} trees. A longer search might do slightly better.
- The probability interval covers uncertainty in the fitted model only.
- Version 1's audit, with its own tables, is in `docs/index.html`.
"""
    (ROOT / "docs/REPORT.md").write_text(text)


if __name__ == "__main__":
    main()
