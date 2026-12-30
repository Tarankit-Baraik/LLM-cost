"""Runs the audit: which policy saves money against the best single model, and is the saving real?"""
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.special import expit

from ..config import CFG
from ..data import sources as data
from ..features import prompt as q
from ..features import segments
from ..models import bradley_terry as bt
from . import policies as pol

R = CFG["routing"]
DECISION_DATE, LIMITS, MAIN_LIMIT, RIDGES = R["decision_date"], R["limits"], R["main_limit"], R["ridges"]
HIDDEN = {"visible": lambda h: np.where(h > 1, 1, h), "main": lambda h: h, "high": lambda h: np.where(h > 1, R["hidden_tokens_high"], h)}


class Setup:
    """Votes, candidate models and prices, all indexed by one model list."""

    def __init__(self, hidden="main"):
        self.v = v = segments.add_segments(data.votes())
        self.models = sorted(set(v.model_a) | set(v.model_b))
        ix = {m: i for i, m in enumerate(self.models)}
        self.n = len(self.models)
        self.a, self.b, self.y = v.model_a.map(ix).to_numpy(), v.model_b.map(ix).to_numpy(), v.y.to_numpy()
        self.group = v.group.to_numpy()
        self.week = v.ts.dt.strftime("%G-%V").to_numpy()
        self.cat = data.catalog().reindex(self.models)
        self.hidden = HIDDEN[hidden](self.cat.hidden.fillna(1).to_numpy())
        self.usd_in, self.usd_out = self.usd(DECISION_DATE)
        self.priced = ~np.isnan(self.usd_in)
        self.strength = bt.fit(q.z_global(v), self.a, self.b, self.y, self.n, 1)[:, 0]
        self.emb = q.embed(v.prompt, "votes")

    def usd(self, date):
        p = data.prices()
        p = p[p.date == date].set_index("price_key")[["usd_in", "usd_out"]]
        return p.reindex(self.cat.price_key.fillna("-")).to_numpy().T

    def spend(self, side):
        m = getattr(self, side)
        return (self.v[f"in_{side}"] * self.usd_in[m] + self.v[f"out_{side}"] * self.hidden[m] * self.usd_out[m]).to_numpy() * pol.PER_1K

    def eligible(self, train, test):
        def count(mask):
            return np.bincount(self.a[mask], minlength=self.n) + np.bincount(self.b[mask], minlength=self.n)
        return self.priced & (count(train) >= R["min_train_votes"]) & (count(test) >= R["min_test_votes"])


def time_split(s):
    test = np.arange(len(s.v)) >= int(CFG["split"]["test_from"] * len(s.v))  # votes are sorted by time
    return ~test & ~np.isin(s.group, s.group[test]), test


def cross_folds(s, allowed, k=5):
    """Group folds. Only weeks in which every candidate played can be scored, so only those are tested."""
    games = pd.crosstab(np.r_[s.week, s.week], np.r_[s.a, s.b]).reindex(columns=np.flatnonzero(allowed), fill_value=0)
    covered = np.isin(s.week, games.index[(games >= 30).all(axis=1)])
    f = np.random.default_rng(0).integers(0, k, s.group.max() + 1)[s.group]
    return [(f != i, (f == i) & covered) for i in range(k)]


def features(s, train):
    return {"cost-only": q.z_global(s.v), "length": q.z_length(s.v), "segment": q.z_segment(s.v),
            "embedding": q.z_embedding(s.v, s.emb, train)}


def pick_ridge(s, z, train):
    """Ridge with the lowest log loss on the last fifth of the training votes."""
    rows = np.flatnonzero(train)
    cut = int(0.8 * len(rows))
    fit, val = rows[:cut], rows[cut:]
    fit = fit[~np.isin(s.group[fit], s.group[val])]

    def loss(r):
        t = bt.fit(z[fit], s.a[fit], s.b[fit], s.y[fit], s.n, r)
        return bt.log_loss(z[val], t, s.a[val], s.b[val], s.y[val]).mean()

    with ThreadPoolExecutor(3) as ex:
        return RIDGES[int(np.argmin(list(ex.map(loss, RIDGES))))]


def build(s, train, test, ridges, allowed):
    """Fits every policy on `train`; returns its choices on `test` and the lambdas used."""
    market = pol.Market(s.v, s.a, s.b, s.models, s.hidden, train)
    cost = market.cost(np.nan_to_num(s.usd_in), np.nan_to_num(s.usd_out))
    tr, te = np.flatnonzero(train), np.flatnonzero(test)
    mean_cost = np.where(allowed, cost[tr].mean(0), np.nan)
    z = features(s, train)
    t = {k: bt.fit(z[k][tr], s.a[tr], s.b[tr], s.y[tr], s.n, ridges.get(k, 1)) for k in z}
    ref = int(np.where(allowed, t["cost-only"][:, 0], -np.inf).argmax())
    picks = {"best single model": np.full(len(te), ref),
             "cheapest model": np.full(len(te), np.nanargmin(mean_cost)),
             "most expensive model": np.full(len(te), np.nanargmax(mean_cost))}
    lams = {}
    for k in z:
        gain = pol.points(z[k], t[k], ref)
        for limit in LIMITS:
            lam = pol.lambda_for_loss(gain, cost, allowed, tr, limit) if limit else 0.0
            lams[k, limit] = lam
            picks[k, limit] = pol.route(gain[te], cost[te], lam, allowed)
        if k == "embedding":
            picks["gate"] = pol.route(gain[te], cost[te], lams["segment", MAIN_LIMIT], allowed)
    # Constant policies: one model for every prompt. The hull holds the models worth mixing at random.
    level = pol.points(np.ones((1, 1)), t["cost-only"], ref)
    flat = np.nan_to_num(mean_cost)[None]
    for limit in LIMITS[1:]:
        lam = pol.lambda_for_loss(level, flat, allowed, np.array([0]), limit)
        picks["one model", limit] = np.full(len(te), pol.route(level, flat, lam, allowed)[0])
    hull = {int(pol.route(level, flat, lam, allowed)[0]) for lam in np.r_[0, np.geomspace(1e-3, 1e4, 400)]}
    for i, m in enumerate(sorted(hull, key=lambda m: flat[0, m])):
        picks["hull", i] = np.full(len(te), m)
    ll = {k: bt.log_loss(z[k][te], t[k], s.a[te], s.b[te], s.y[te]) for k in z}
    return picks, lams, ll, ref


def describe(s, pick):
    share = pd.Series(pick).value_counts(normalize=True)
    return {s.models[i]: round(float(v), 3) for i, v in share.head(6).items()}


def summarise(s, ev, picks, lams=None):
    ref = ev.score(picks["best single model"])
    hull = [ev.score(p) for k, p in picks.items() if isinstance(k, tuple) and k[0] == "hull"]
    hull_cost = np.stack([h[1] for h in hull])
    hull_pts = np.stack([100 * expit(h[0] - ref[0]) for h in hull])
    order = np.argsort(hull_cost, axis=0)
    hc, hp = np.take_along_axis(hull_cost, order, 0), np.take_along_axis(hull_pts, order, 0)
    out = []
    for k, p in picks.items():
        if k == "gate" or (isinstance(k, tuple) and k[0] == "hull"):
            continue
        sc = ev.score(p)
        row = {"policy": k if isinstance(k, str) else k[0], "limit": None if isinstance(k, str) else k[1],
               **pol.compare(sc, ref), "models": describe(s, p)}
        pts = 100 * expit(sc[0] - ref[0])
        mix = np.array([np.interp(sc[1][i], hc[:, i], hp[:, i]) for i in range(len(pts))])
        row["vs_random_mix"] = pol.ci(pts - mix)
        out.append(row)
    if lams:
        lam = lams["segment", MAIN_LIMIT]
        u = [100 * expit(x[0] - ref[0]) - lam * x[1] for x in (ev.score(picks["gate"]), ev.score(picks["segment", MAIN_LIMIT]))]
        return out, {"lambda": lam, "utility_gain_points": pol.ci(u[0] - u[1])}
    return out


def evaluator(s, rows, weight=None):
    return pol.Evaluator(s.a[rows], s.b[rows], s.y[rows], s.strength, np.nan_to_num(s.spend("a"))[rows],
                         np.nan_to_num(s.spend("b"))[rows], s.group[rows], s.week[rows], s.n, weight, R["bootstrap_draws"])


def later_votes(s):
    """Train on earlier votes, test on later ones. Decides the pre-registered gate."""
    train, test = time_split(s)
    z = features(s, train)
    ridges = {k: pick_ridge(s, z[k], train) for k in ("length", "segment", "embedding")}
    allowed = s.eligible(train, test)
    picks, lams, ll, ref = build(s, train, test, ridges, allowed)
    ev = evaluator(s, test)
    rows, gate = summarise(s, ev, picks, lams)
    d = ll["segment"] - ll["embedding"]
    boot = (ev.boot * d[:, None]).sum(0) / ev.boot.sum(0)
    gate["passed"] = gate["utility_gain_points"][1] > 0
    return {"train_votes": int(train.sum()), "test_votes": int(test.sum()), "candidates": int(allowed.sum()),
            "test_from": str(s.v.ts[test].min().date()), "reference": s.models[ref], "ridge": ridges,
            "log_loss": {k: round(float(v.mean()), 5) for k, v in ll.items()},
            "log_loss_gain_embedding_vs_segment": [round(x, 5) for x in (boot[0], *np.percentile(boot[1:], [2.5, 97.5]))],
            "gate": gate, "policies": rows}, ridges, allowed, picks


def cross_fitted(s, ridges, allowed):
    """Same policies on more votes: every vote is scored by policies that never saw its group."""
    parts = [(np.flatnonzero(te), build(s, tr, te, ridges, allowed)) for tr, te in cross_folds(s, allowed)]
    rows = np.concatenate([p[0] for p in parts])
    # Folds can disagree on how many models are worth mixing; keep the mixes they share.
    shared = set.intersection(*(set(p[1][0]) for p in parts))
    picks = {k: np.concatenate([p[1][0][k] for p in parts]) for k in parts[0][1][0] if k in shared}
    key = (s.v.seg + "/" + s.v.lang).iloc[rows]
    share = segments.wildchat_mix(s.v)
    weight = key.map(share / key.value_counts(normalize=True)).to_numpy()
    out = {"votes": len(rows), "from": str(s.v.ts.iloc[rows].min().date()),
           "hull": list(dict.fromkeys(s.models[np.bincount(p).argmax()] for k, p in picks.items() if k[0] == "hull"))}
    for name, w in (("arena", None), ("wildchat", weight)):
        ev = evaluator(s, rows, w)
        out[name] = summarise(s, ev, picks)
        ref = ev.score(picks["best single model"])
        out[f"{name}_models"] = {s.models[m]: pol.compare(ev.score(np.full(len(rows), m)), ref) for m in np.flatnonzero(allowed)}
    return out


def routellm(s, picks):
    """RouteLLM's released BERT router, choosing between the best model and the cheap one picked in training."""
    _, test = time_split(s)
    score = np.load(data.RESULTS / "routellm_scores.npy")
    strong, weak = picks["best single model"], picks["one model", LIMITS[-1]]
    ev, out = evaluator(s, test), []
    ref, cheap = ev.score(strong), ev.score(weak)
    for share in (0.25, 0.5, 0.75):
        sc = ev.score(np.where(score <= np.quantile(score, share), weak, strong))
        mix = (1 - share) * 50 + share * 100 * expit(cheap[0] - ref[0])
        out.append({"weak_share": share, **pol.compare(sc, ref),
                    "vs_random_same_share": pol.ci(100 * expit(sc[0] - ref[0]) - mix)})
    return {"strong": s.models[strong[0]], "weak": s.models[weak[0]], "settings": out}


def save(name, obj):
    data.RESULTS.mkdir(exist_ok=True)
    (data.RESULTS / name).write_text(json.dumps(obj, indent=1, default=float) + "\n")


def run(hidden):
    s = Setup(hidden)
    later, ridges, allowed, picks = later_votes(s)
    save(f"later_votes_{hidden}.json", later)
    if hidden == "main" and (data.RESULTS / "routellm_scores.npy").exists():
        save("routellm.json", routellm(s, picks))
    save(f"cross_fitted_{hidden}.json", cross_fitted(s, ridges, allowed))


if __name__ == "__main__":
    segments.wildchat_mix(Setup().v)  # downloads and embeds once, before three processes need the same files
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(run, HIDDEN))
