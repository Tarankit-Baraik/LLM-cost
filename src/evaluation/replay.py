"""Shelf life: freeze a policy, replay real prices and retirements month by month, compare with a re-tuned one."""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from ..config import CFG
from ..data import sources as data
from ..features import prompt as q
from ..models import bradley_terry as bt
from . import audit
from . import policies as pol

SAMPLE, DRAWS, LIMITS = (CFG["replay"][k] for k in ("sample", "draws", "limits"))


def timeline(s):
    """Per date and model: price (last known value carried forward) and whether it can still be bought."""
    p = data.prices()
    dates = sorted(d for d in p.date.unique() if d >= audit.DECISION_DATE)
    keys = s.cat.price_key.fillna("-").to_numpy()
    retired = pd.to_datetime(data.retirement(p).reindex(keys).to_numpy())
    grid = {c: p.pivot(index="date", columns="price_key", values=c).ffill().reindex(columns=keys).loc[dates].to_numpy()
            for c in ("usd_in", "usd_out")}
    alive = np.array([[pd.isna(r) or r > pd.Timestamp(d) for r in retired] for d in dates])
    return dates, grid["usd_in"], grid["usd_out"], alive, retired


def frozen_choice(utility, alive):
    """The policy keeps its original ranking and falls back to its next choice when a model retires."""
    return np.where(alive, utility, -np.inf).argmax(1)


def one_draw(draw):
    """Every start month, every later month. Draw 0 is the real sample; the rest resample groups of votes."""
    s, allowed, ridge = _state
    dates, usd_in, usd_out, alive, _ = timeline(s)
    market = pol.Market(s.v, s.a, s.b, s.models, s.hidden, np.ones(len(s.v), bool))
    rows = np.random.default_rng(0).choice(len(s.v), SAMPLE, replace=False)
    market.seg, market.tokens_in = market.seg[rows], market.tokens_in[rows]
    costs = [market.cost(np.nan_to_num(i), np.nan_to_num(o)) for i, o in zip(usd_in, usd_out)]
    w = None
    if draw:
        n = s.group.max() + 1
        w = np.bincount(np.random.default_rng(draw).integers(0, n, n), minlength=n)[s.group].astype(float)
    overall = bt.fit(q.z_global(s.v), s.a, s.b, s.y, s.n, 1, w)[:, 0]
    ref = int(np.where(allowed & alive[0], overall, -np.inf).argmax())
    z = q.z_segment(s.v)
    gain = pol.points(z[rows], bt.fit(z, s.a, s.b, s.y, s.n, ridge, w), ref)
    at, out = np.arange(SAMPLE), []
    # "one model" sees only averages, so it picks the same model for every prompt.
    views = {"one model": (gain.mean(0)[None], [c.mean(0)[None] for c in costs]), "segment table": (gain, costs)}
    for (name, (g, c)), limit, start in product(views.items(), LIMITS, range(len(dates) - 1)):
        ok = allowed & alive[start]
        lam = pol.lambda_for_loss(g, c[start], ok, np.arange(len(g)), limit)
        plan = np.where(ok, g - lam * c[start], -np.inf)
        first = plan.argmax(1)
        for i in range(start, len(dates)):
            frozen, tuned = frozen_choice(plan, alive[i]), pol.route(g, c[i], lam, allowed & alive[i])
            f, t = np.broadcast_to(frozen, SAMPLE), np.broadcast_to(tuned, SAMPLE)
            q_f, q_t = gain[at, f].mean(), gain[at, t].mean()
            usd_f, usd_t = costs[i][at, f].mean(), costs[i][at, t].mean()
            regret = q_t - q_f - lam * (usd_t - usd_f)
            out.append((draw, name, limit, dates[start], i - start, q_f, q_t, usd_f, usd_t, regret,
                        100 * regret / lam / usd_f if lam else 0.0, 100 * (~alive[i][first]).mean(),
                        s.models[pd.Series(f).mode()[0]], s.models[pd.Series(t).mode()[0]]))
    return out


COLUMNS = ["draw", "policy", "limit", "start", "age", "q_frozen", "q_tuned", "usd_frozen", "usd_tuned", "regret_points",
           "regret_pct_of_spend", "displaced_pct", "main_frozen", "main_tuned"]
_state = None


def _init(hidden):
    global _state
    s = audit.Setup(hidden)
    train, test = audit.time_split(s)
    ridge = json.loads((data.RESULTS / f"later_votes_{hidden}.json").read_text())["ridge"]["segment"]
    _state = s, s.eligible(train, test), ridge


def interval(df, col, by):
    """Mean over start months for each draw, then the real sample's value with a 95% range over draws."""
    m = df.groupby(["draw", *by])[col].mean().unstack("draw")
    return {k if isinstance(k, str) else "|".join(map(str, k)): pol.ci(r.to_numpy()) for k, r in m.iterrows()}


def main(hidden="main"):
    with ProcessPoolExecutor(4, initializer=_init, initargs=(hidden,)) as ex:
        df = pd.DataFrame([r for part in ex.map(one_draw, range(DRAWS + 1)) for r in part], columns=COLUMNS)
    _init(hidden)
    s, allowed, _ = _state
    dates, _, _, alive, retired = timeline(s)
    gone = [(s.models[i], str(retired[i].date())) for i in np.flatnonzero(allowed & ~alive[-1])]
    keys = s.cat.price_key[allowed]
    p = data.prices()
    p = p[(p.date >= dates[0]) & p.price_key.isin(keys)].groupby("price_key")[["usd_in", "usd_out"]].nunique()
    repriced = sorted(keys.index[keys.isin(p.index[(p > 1).any(axis=1)])])
    real = df[df.draw == 0]
    first = real[real.start == dates[0]]
    audit.save("shelf_life.json", {
        "dates": dates, "candidates": int(allowed.sum()), "repriced": repriced, "retired": sorted(gone, key=lambda x: x[1]),
        "still_sold": [int((allowed & a).sum()) for a in alive],
        "by_age": {c: interval(df, c, ["policy", "limit", "age"]) for c in ("regret_points", "regret_pct_of_spend", "displaced_pct")},
        "from_first_start": first.drop(columns=["draw", "start"]).to_dict("records")})


if __name__ == "__main__":
    main()
