"""Do published ratings, which drive the 2026 recommendations, predict real votes from July 2026?

The rules were fixed in PROGRESS.md before any winner was read. Nothing is fitted to these votes except the strengths that judge the pick.
"""
import json
import re

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from ..config import ARTIFACTS, CACHE, CFG, RAW
from ..data import leaderboard as lb
from ..data.sources import HF, download, snapshots
from ..models import bradley_terry as bt
from ..models.families import log_loss
from ..models.train import save
from . import metrics as mt
from .current import points_lost

C, V = CFG["current_models"], CFG["votes_2026"]
SCALE = np.log(10) / 400  # rating points to log odds


def votes():
    """One row per vote. The generated websites are never kept: their licence depends on each provider."""
    import duckdb

    out = CACHE / "votes_2026.parquet"
    if not out.exists():
        raw = download(HF.format(V["dataset"], V["file"]), RAW / "webdev/preference.parquet")
        v = duckdb.execute("select session_id as session, timestamp as ts, model_a, model_b, winner from read_parquet(?)", [str(raw)]).df()
        if len(v) != V["expected_votes"] or not v.winner.isin(["model_a", "model_b"]).all():
            raise ValueError(f"expected {V['expected_votes']} votes for model_a or model_b, got {len(v)}: the dataset changed")
        v.to_parquet(out)
    return pd.read_parquet(out)


def matcher(rated):
    """Published names, best rated first -> function from a vote's model name to a published name or None."""
    full, base = {}, {}
    for n in rated:
        full.setdefault(lb.norm(n), n)
        base.setdefault(lb.spellings(n)[-1], n)

    def find(name):
        name = re.sub(r"-webdev$", "", name)
        return None if name.startswith("private-") else full.get(lb.norm(name)) or base.get(lb.spellings(name)[-1])
    return find


def pick(ratings, index, orgs, use, limit):
    """The recommender's rule for code prompts: the cheapest model within the limit, all answers equally long."""
    usd = {}
    for m, r in ratings.items():
        hit = lb.price(index, m, orgs[m])
        if hit and points_lost(r, max(ratings.values())) <= limit:
            usd[m] = use["tokens_in"] * hit[2] + use["tokens_out"] * (CFG["serving"]["hidden_ratio"] if lb.is_reasoning(m) else 1) * hit[3]
    return min(usd, key=usd.get), usd


def check(v, table, index, use):
    y = (v.winner == "model_a").to_numpy(float)
    t = table[table.category == C["categories"]["code"]].sort_values("rating", ascending=False)
    rating, orgs = dict(zip(t.model_name, t.rating)), dict(zip(t.model_name, t.organization))
    overall = table[table.category == C["categories"]["other"]].set_index("model_name").rating
    find = matcher(t.model_name)
    a, b = v.model_a.map(find), v.model_b.map(find)
    ok = (a.notna() & b.notna() & (a != b)).to_numpy()
    gap = SCALE * (a[ok].map(rating) - b[ok].map(rating)).to_numpy(float)
    gap_all = SCALE * (a[ok].map(overall) - b[ok].map(overall)).to_numpy(float)
    group, coin = v.session[ok].to_numpy(), np.log(2)
    slope = lambda w: minimize_scalar(lambda s: (w * log_loss(s * gap, y[ok])).sum(), bounds=(-3, 5), method="bounded").x
    out = {
        "votes": int(ok.sum()), "models": int(pd.concat([a[ok], b[ok]]).nunique()), "auc": float(roc_auc_score(y[ok], gap)),
        "log_loss": float(log_loss(gap, y[ok]).mean()), "coin": float(coin), "gain": mt.mean_interval(coin - log_loss(gap, y[ok]), group),
        "gain_overall": mt.mean_interval(coin - log_loss(gap_all, y[ok]), group),
        "slope": [float(slope(np.ones(ok.sum()))), *mt.interval([slope(w) for w in mt.group_draws(group, CFG["evaluation"]["auc_draws"])])]}
    out["ratings_carry_over"] = out["gain"][1] > 0

    # Strengths from every vote, unrated models included, because they connect the rated ones.
    names, code = np.unique(np.r_[a.fillna(v.model_a), b.fillna(v.model_b)].astype(str), return_inverse=True)
    ia, ib, one = code[:len(v)], code[len(v):], np.ones((len(v), 1))
    seen = {m: rating[m] for m in names if m in rating}
    best = max(seen, key=seen.get)
    strength = [bt.fit(one, ia, ib, y, len(names), 1, w)[:, 0] for w in [None, *mt.group_draws(v.session.to_numpy(), V["draws"])]]
    at = {m: i for i, m in enumerate(names)}
    out["best"], out["limits"] = best, []
    for limit in C["limits"]:
        m, usd = pick(seen, index, orgs, use, limit)
        lost = [50 - 100 * expit(s[at[m]] - s[at[best]]) for s in strength]
        full = pick({best: seen[best]}, index, orgs, use, 0)[1][best]
        out["limits"].append({"limit": limit, "pick": m, "rating_says": float(points_lost(seen[m], seen[best])), "lost": [float(lost[0]), *mt.interval(lost[1:])],
                              "saved_pct": float(100 * (1 - usd[m] / full)), "holds": bool(np.percentile(lost[1:], 97.5) <= limit)})
    n = pd.Series(np.r_[ia, ib]).value_counts()
    out["by_model"] = [{"model": m, "rating": float(r), "votes": int(n[at[m]]), "win_rate_against_best": float(100 * expit(strength[0][at[m]] - strength[0][at[best]])),
                        "rating_says": float(50 - points_lost(r, seen[best]))} for m, r in seen.items()]
    return out


def main():
    v = votes()
    t = lb.ratings("full")
    t["date"] = t.leaderboard_publish_date.astype(str).str[:10]
    first = v.ts.min()[:10]
    use = next(u for u in json.loads((ARTIFACTS / "shelf_life_2026.json").read_text())["usage"] if u["type"] == "code")
    dates = {"before the votes": (t.date[t.date < first].max(), first), "latest": (t.date.max(), snapshots().index.max())}
    save("votes_2026.json", {"dataset": V["dataset"], "votes": len(v), "from": first, "to": v.ts.max()[:10], "checks": {
        k: {"ratings": d, "prices": p, **check(v, t[t.date == d], lb.price_index(p), use)} for k, (d, p) in dates.items()}})


if __name__ == "__main__":
    main()
