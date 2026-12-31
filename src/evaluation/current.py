"""Models on sale today: ratings with prices for the recommender, and a shelf-life replay that includes new releases.

Quality here comes from published ratings. No vote in our data ever saw these models.
"""
import numpy as np
import pandas as pd
from scipy.special import expit

from ..config import ARTIFACTS, CFG
from ..data import leaderboard as lb
from ..data import sources
from ..features import segments
from ..models.train import save

C = CFG["current_models"]
TYPES = list(C["categories"])


def points_lost(rating, best):
    """How far below an even split a model lands against the best one, in points."""
    return 50 - 100 * expit((rating - best) * np.log(10) / 400)


def usage():
    """Per prompt type: share of real chat traffic, and average input and output tokens per prompt over all arena models."""
    v = segments.add_segments(sources.votes())
    mix = segments.wildchat_mix(v)
    share = mix.groupby(mix.index.str.split("/").str[0]).sum()
    t = pd.DataFrame({"tokens_in": (v.in_a + v.in_b) / 2, "tokens_out": (v.out_a + v.out_b) / 2}).groupby(v.seg).mean()
    t["share"] = share / share.sum()
    return t.loc[TYPES]


def today():
    t = lb.ratings("latest")
    dates = {"ratings_date": str(t.leaderboard_publish_date.max())[:10], "price_date": sources.snapshots().index.max()}
    index = lb.price_index(dates["price_date"])
    wide = t.pivot(index="model_name", columns="category", values="rating")
    info = t[t.category == "overall"].set_index("model_name")
    rows, out = [], []
    for name, r in info.sort_values("rating", ascending=False).iterrows():
        hit = lb.price(index, name, r.organization)
        reason = "no exact price match" if hit is None else "too few votes" if r.vote_count < C["min_votes"] else None
        if reason:
            out.append({"model": name, "organization": r.organization, "rating": r.rating, "reason": reason})
            continue
        rows.append({"model": name, "organization": r.organization, "license": r.license, "votes": int(r.vote_count), "price_source": hit[1], "usd_in": hit[2],
                     "usd_out": hit[3], "reasoning": lb.is_reasoning(name), "overall_lower": r.rating_lower, "overall_upper": r.rating_upper,
                     **{c: wide.loc[name].get(c) for c in dict.fromkeys([*C["categories"].values(), *C["extra_categories"]])}, **dates})
    pd.DataFrame(rows).to_parquet(ARTIFACTS / "current_models.parquet", compression="zstd")
    save("current_excluded.json", {**dates, "priced": len(rows), "excluded": out})


def snapshots(use):
    """Per month: rating by prompt type and cost per 1,000 prompts, one row per API model at its best-rated setting."""
    t = lb.ratings("full")
    t = t[t.category.isin(C["categories"].values())].assign(date=lambda x: x.leaderboard_publish_date.astype(str).str[:10])
    size = t.groupby(["date", "category"]).size().unstack(fill_value=0)
    published = np.sort(size.index[size.min(axis=1) >= C["min_table_share"] * size[C["categories"]["other"]]])
    out = {}
    for d in sorted(x for x in sources.snapshots().index if x >= C["since"]):
        now = t[t.date == published[published <= d][-1]]
        index = lb.price_index(d)
        names = now[["model_name", "organization"]].drop_duplicates()
        hit = {n: lb.price(index, n, o) for n, o in names.itertuples(index=False)}
        now = now.assign(api=now.model_name.map(lambda n: hit[n] and lb.spellings(n)[-1]))
        r = now.dropna(subset=["api"]).pivot_table(index="api", columns="category", values="rating", aggfunc="max")[list(C["categories"].values())].dropna()
        usd = pd.DataFrame({lb.spellings(n)[-1]: h[2:] for n, h in hit.items() if h}, index=["in", "out"]).T.loc[r.index]
        cost = pd.DataFrame({k: (u.tokens_in * usd["in"] + u.tokens_out * usd["out"]) / 1000 for k, u in use.iterrows()})
        r.columns = TYPES
        out[d] = r.astype(float), cost.astype(float)
    return out


def shelf_life(use):
    """`use` comes from usage()."""
    snap, share, rows = snapshots(use), use.share.to_numpy(), []
    dates = list(snap)

    def tune(d, limit):
        """Cheapest model within the limit, per prompt type."""
        r, c = snap[d]
        return [c[k][points_lost(r[k], r[k].max()) <= limit].idxmin() for k in TYPES]

    for limit in C["limits"]:
        for i, start in enumerate(dates[:-1]):
            plan, last = tune(start, limit), {}
            for age, d in enumerate(dates[i:]):
                r, c = snap[d]
                fresh = tune(d, limit)

                def state(models):
                    lost, usd, gone = [], [], 0
                    for k, m in zip(TYPES, models):
                        if m in r.index:
                            last[k, m] = r[k][m], c[k][m]
                        else:
                            gone += share[TYPES.index(k)]
                        # A model that left the table or the price list keeps its last known rating and price.
                        rating, cost = last[k, m]
                        lost.append(points_lost(rating, r[k].max()))
                        usd.append(cost)
                    return share @ lost, share @ usd, gone
                f, t = state(plan), state(fresh)
                rows.append({"limit": limit, "start": start, "date": d, "age": age, "loss_frozen": f[0], "loss_tuned": t[0], "usd_frozen": f[1], "usd_tuned": t[1],
                             "unlisted_share": f[2], "models_frozen": ", ".join(dict.fromkeys(plan)), "models_tuned": ", ".join(dict.fromkeys(fresh))})
    save("shelf_life_2026.json", {"dates": dates, "models": [len(snap[d][0]) for d in dates], "usage": use.reset_index(names="type").to_dict("records"), "rows": rows})


if __name__ == "__main__":
    today()
    shelf_life(usage())
