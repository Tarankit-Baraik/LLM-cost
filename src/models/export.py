"""Packs everything a live prediction needs into one file, and checks its intervals on the test period."""
import json
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd

from .. import traffic
from ..config import ARTIFACTS, CACHE, CFG, RESULTS, ROOT, SEED
from ..evaluation import analysis, audit
from ..evaluation import policies as pol
from ..features import prompt as q
from ..features.build import CELLS, load
from . import bradley_terry as bt
from .families import Model
from .train import inputs, save

M = CFG["models"]


def bag(i):
    """LightGBM refitted on a resample of vote groups. The spread over refits shows how unsure the fit is."""
    d, best = load(), json.loads((ARTIFACTS / "tuning/preference_lightgbm.json").read_text())
    rng, g = np.random.default_rng(SEED + 1 + i), d.group.max() + 1
    times = np.bincount(rng.integers(0, g, g), minlength=g)[d.group] * d.train
    x, y = inputs(d, "preference", np.repeat(np.arange(len(times)), times))
    return Model("lightgbm", "preference", best["best_params"], best["trees"]).fit(x, y)


def training_mix(d):
    """What the training prompts looked like, as the live detector sees them. Live traffic is compared with this."""
    cells = [CELLS[c].split("/") for c in d.cell[d.train]]
    save("training_mix.json", traffic.shares([traffic.describe(k, lang == "en", n) for (k, lang), n in zip(cells, d.v.chars[d.train])]))


def main():
    d, training = load(), json.loads((ARTIFACTS / "training.json").read_text())
    winner, _, tree, _ = analysis.pick("preference")
    cost, _, _, _ = analysis.pick("cost")
    get = lambda task, f: joblib.load(CACHE / f"models/{task}_{f}.joblib")
    weights = training["preference"]["blend"]["params"] if winner == "blend" else {winner: 1.0}
    with ProcessPoolExecutor(4) as ex:
        bags = list(ex.map(bag, range(M["bagged_models"])))

    val, test, side = analysis.table("cost", "val"), analysis.table("cost", "test"), (1 - M["interval"]) / 2
    err = (val.y - val[cost]).to_numpy()
    n = len(err)
    # Split-conformal limits: residual quantiles from validation folds, with the usual finite-sample correction.
    low, high = np.quantile(err, max(np.floor((n + 1) * side) / n, 0)), np.quantile(err, min(np.ceil((n + 1) * (1 - side)) / n, 1))
    miss = test.y - test[cost]
    x, _ = inputs(d, "preference", np.flatnonzero(d.test)[::20])
    spread = np.quantile([b.predict(x) for b in bags], [side, 1 - side], axis=0)

    s = audit.Setup("main")
    train, held = audit.time_split(s)
    router = json.loads((ARTIFACTS / "router.json").read_text())
    ridge = json.loads((RESULTS / "later_votes_main.json").read_text())["ridge"]["segment"]
    z = q.z_segment(s.v)
    v = d.v[d.train & (d.v.turns == 1)]
    per_char = ((v.in_a + v.in_b) / 2 / v.chars).groupby(v.lang).median()
    d.enc.type_p = d.enc.en_p = None  # one row per training vote; a live prediction never reads them
    bundle = {
        "encoder": d.enc, "tables": d.tables.last_day(), "weights": weights, "preference": {f: get("preference", f) for f, w in weights.items() if w > 0},
        "explainer": get("preference", tree), "names": {"winner": analysis.NAMES[winner], "explainer": analysis.NAMES[tree], "cost": analysis.NAMES[cost]},
        "bags": bags, "cost": get("cost", cost), "cost_limits": (float(low), float(high)),
        "cost_correction": float(np.expm1(val.y).mean() / np.expm1(val[cost]).mean()), "tokens_per_char": per_char.to_dict(),
        "usd": np.c_[s.usd_in, s.usd_out], "hidden": s.hidden, "allowed": s.eligible(train, held),
        # Version 1's table, used for routing unless the new models passed the routing test.
        "table": bt.fit(z[train], s.a[train], s.b[train], s.y[train], s.n, ridge),
        "table_tokens": pol.Market(s.v, s.a, s.b, s.models, np.ones(s.n), train).out,  # visible tokens by model and prompt type
        "use_new_models": router["gate"]["passed"],
        "lambdas": {str(r["limit"]): r["lambda"] for r in router["scenarios"]["main"] if r["policy"] == "Prompt-type table (v1)"},
        "votes_until": str(d.v.ts.max().date())}
    joblib.dump(bundle, ROOT / CFG["serving"]["bundle"], compress=("xz", 3))
    training_mix(d)
    save("serving_info.json", {
        "preference_model": bundle["names"]["winner"], "explained_by": bundle["names"]["explainer"], "cost_model": bundle["names"]["cost"],
        "router": "new models" if bundle["use_new_models"] else "prompt-type table (v1)", "interval": M["interval"], "votes_until": bundle["votes_until"],
        "token_interval_coverage_on_test": float(((miss >= low) & (miss <= high)).mean()), "token_length_correction": bundle["cost_correction"],
        "median_probability_interval_width_points": float(100 * np.median((1 / (1 + np.exp(-spread[1])) - 1 / (1 + np.exp(-spread[0]))))),
        "size_mb": round((ROOT / CFG["serving"]["bundle"]).stat().st_size / 1e6, 2)})


if __name__ == "__main__":
    main()
