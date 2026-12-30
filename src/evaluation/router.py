"""Does the version 2 router beat version 1's prompt-type table on later votes? Same evaluator, same prices, same lambda."""
import json
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from ..config import ARTIFACTS, CACHE, CFG, RESULTS
from ..features.build import load
from ..models import bradley_terry as bt
from ..models.families import FAMILIES
from ..models.train import save
from . import audit
from . import policies as pol
from .analysis import NAMES, pick, table

LIMITS, MAIN = CFG["routing"]["limits"][1:], CFG["routing"]["main_limit"]


def margins(d, family, rows, m, ref, day):
    """Log odds that model m beats the reference on each prompt."""
    n = len(rows)
    x = d.tables.pair(d.ctx.iloc[rows], day, d.cell[rows], d.topic[rows], np.full(n, m), np.full(n, ref))
    return joblib.load(CACHE / f"models/preference_{family}.joblib").predict(x)


def tokens(d, family, rows, m, day, correction):
    """Expected visible output tokens per prompt for model m."""
    x = d.tables.single(d.ctx.iloc[rows], day, d.cell[rows], d.topic[rows], np.full(len(rows), m))
    per_answer = np.expm1(joblib.load(CACHE / f"models/cost_{family}.joblib").predict(x)) * correction
    return np.maximum(per_answer, 1) * d.v.turns.to_numpy()[rows]


def _job(a):
    kind, family, m, ref, frozen, correction = a
    d = load()
    rows = np.flatnonzero(d.test)
    # Frozen history: the tables as they stood on the first morning of the test period.
    day = np.full(len(rows), d.day[rows].min()) if frozen else d.day[rows]
    return margins(d, family, rows, m, ref, day) if kind == "margin" else tokens(d, family, rows, m, day, correction)


def main():
    s, d = audit.Setup("main"), load()
    train, test = audit.time_split(s)
    allowed, rows = s.eligible(train, test), np.flatnonzero(test)
    assert s.models == d.models and (test == d.test).all() and (train == d.train).all()
    v1 = json.loads((RESULTS / "later_votes_main.json").read_text())
    picks, lams, _, ref = audit.build(s, train, test, v1["ridge"], allowed)

    winner, _, _, _ = pick("preference")
    cost_winner, _, _, _ = pick("cost")
    weights = json.loads((ARTIFACTS / "training.json").read_text())["preference"]["blend"]["params"]
    use = {f: w for f, w in weights.items() if w > 0} if winner == "blend" else {winner: 1.0}
    val = table("cost", "val")
    correction = float(np.expm1(val.y).mean() / np.expm1(val[cost_winner]).mean())
    ids = np.flatnonzero(allowed)
    jobs = [("margin", f, m, ref, z, None) for z in (False, True) for f in use for m in ids if m != ref]
    jobs += [("tokens", cost_winner, m, ref, z, correction) for z in (False, True) for m in ids]
    with ProcessPoolExecutor(4) as ex:
        got = dict(zip(jobs, ex.map(_job, jobs, chunksize=2)))

    def ml_gain(frozen):
        g = np.full((len(rows), s.n), 50.0)
        for m in ids:
            if m != ref:
                g[:, m] = 100 * expit(sum(w * got["margin", f, m, ref, frozen, None] for f, w in use.items()))
        return g

    z = audit.q.z_segment(s.v)
    t = bt.fit(z[train], s.a[train], s.b[train], s.y[train], s.n, v1["ridge"]["segment"])
    table_gain = pol.points(z[rows], t, ref)
    h = d.tables.t["h_bt"][d.day[rows]]
    gains = {"table": table_gain, "ml": ml_gain(False), "ml_frozen": ml_gain(True), "daily": 100 * expit(h - h[:, [ref]])}

    out = {"winner": NAMES[winner], "cost_winner": NAMES[cost_winner], "reference": s.models[ref], "limits": LIMITS, "main_limit": MAIN, "scenarios": {}}
    for hidden, f in audit.HIDDEN.items():
        s.hidden = f(s.cat.hidden.fillna(1).to_numpy())
        market = pol.Market(s.v, s.a, s.b, s.models, s.hidden, train)
        usd_in, usd_out = np.nan_to_num(s.usd_in), np.nan_to_num(s.usd_out)
        costs = {"average": market.cost(usd_in, usd_out)[rows]}
        for name, z in (("model", False), ("model_frozen", True)):
            tok = np.zeros((len(rows), s.n))
            for m in ids:
                tok[:, m] = got["tokens", cost_winner, m, ref, z, correction]
            costs[name] = (market.tokens_in[rows][:, None] * usd_in + tok * s.hidden * usd_out) * pol.PER_1K
        ev = audit.evaluator(s, test)
        base = ev.score(np.full(len(rows), ref))
        lam_of = {k: pol.lambda_for_loss(pol.points(audit.q.z_segment(s.v), t, ref), market.cost(usd_in, usd_out), allowed, np.flatnonzero(train), k) for k in LIMITS}
        policies = {"Prompt-type table (v1)": ("table", "average"), "New preference and cost models": ("ml", "model"),
                    "New models, history frozen": ("ml_frozen", "model_frozen"), "New preference model only": ("ml", "average"),
                    "New cost model only": ("table", "model"), "Leaderboard, refitted daily": ("daily", "average")}
        res = []
        for limit in LIMITS:
            lam = lam_of[limit]
            scored = {k: ev.score(pol.route(gains[g], costs[c], lam, allowed)) for k, (g, c) in policies.items()}
            u = {k: 100 * expit(x[0] - base[0]) - lam * x[1] for k, x in scored.items()}
            first = u["Prompt-type table (v1)"]
            res += [{"policy": k, "limit": limit, "lambda": lam, **pol.compare(x, base), "utility_gain_points": pol.ci(u[k] - first)} for k, x in scored.items()]
        out["scenarios"][hidden] = res
    if abs(lams["segment", MAIN] - next(r["lambda"] for r in out["scenarios"]["main"] if r["limit"] == MAIN)) > 1e-9:
        raise ValueError("lambda differs from version 1")
    gate = next(r for r in out["scenarios"]["main"] if r["limit"] == MAIN and r["policy"] == "New preference and cost models")
    out["gate"] = {"utility_gain_points": gate["utility_gain_points"], "passed": gate["utility_gain_points"][1] > 0}
    save("router.json", out)


if __name__ == "__main__":
    main()
