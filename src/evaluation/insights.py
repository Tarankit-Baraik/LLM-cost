"""Descriptive insights added after the main analysis: python -m src.evaluation.insights -> artifacts/insights.json

Nothing here chose a model or a setting, and no rule was fixed for it in advance.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from ..config import ARTIFACTS, CFG, ROOT, SEED
from ..data import sources
from ..features import segments
from ..features.build import load
from ..features.prompt import SEGMENTS
from ..models import bradley_terry as bt
from ..models.families import Model, loss
from ..models.train import TASKS, folds, inputs, save
from . import current
from .metrics import mean_interval

I = CFG["insights"]


def taste(v, x):
    """What wins a vote, on its own and beyond what the two models' strengths explain."""
    models, ix = np.unique(np.r_[v.model_a, v.model_b], return_inverse=True)
    a, b, one = ix[:len(v)], ix[len(v):], np.ones((len(v), 1))
    t = bt.fit(one, a, b, v.y.to_numpy(), len(models), 1)
    extra = v.y.to_numpy() - expit((t[a] - t[b])[:, 0])
    out = {}
    for name, left, right in (("length", v.out_a, v.out_b), ("format", x.lk_fmt_a, x.lk_fmt_b)):
        gap = np.log2((left + 1) / (right + 1)).to_numpy()
        # Each vote counts from the side with more, so a bin answers "how often does the longer answer win".
        sign, size = np.sign(gap), np.abs(gap)
        score, beyond = np.where(sign > 0, v.y, 1 - v.y), extra * sign
        rows = []
        for lo, hi in zip(I["ratio_bins"], [*I["ratio_bins"][1:], np.inf]):
            k = (sign != 0) & (size >= np.log2(lo)) & (size < np.log2(hi))
            rows.append({"from": lo, "to": None if np.isinf(hi) else hi, "votes": int(k.sum()),
                         "score": mean_interval(100 * score[k], v.group[k]), "beyond_model": mean_interval(100 * beyond[k], v.group[k])})
        out[name] = {"bins": rows, "all": mean_interval(100 * score[sign != 0], v.group[sign != 0]),
                     "beyond_model": mean_interval(100 * beyond[sign != 0], v.group[sign != 0])}
    out["left_side"] = mean_interval(100 * v.y, v.group)
    parts = {"All votes": np.ones(len(v), bool)} | {k.capitalize(): (v.seg == k).to_numpy() for k in current.TYPES} | {
        "English": (v.lang == "en").to_numpy(), "Other languages": (v.lang != "en").to_numpy()}
    out["outcomes"] = [{"group": g, "votes": int(k.sum()), "winner": 100 * float((v.y[k] != 0.5).mean()), "tie": 100 * float((v.winner[k] == "tie").mean()),
                        "both_bad": 100 * float((v.winner[k] == "both_bad").mean())} for g, k in parts.items()]
    return out


def spend(v):
    """How unevenly output tokens, the larger part of the bill, are spread over answers and prompt types."""
    tokens = np.sort(np.r_[v.out_a, v.out_b])[::-1].astype(float)
    share = np.cumsum(tokens) / tokens.sum()
    at = np.linspace(0, 1, 101)
    kind, both = v.seg, v.out_a + v.out_b
    return {"curve": {"answers": at.tolist(), "tokens": np.interp(at, np.arange(1, len(tokens) + 1) / len(tokens), share, left=0).tolist()},
            "median": float(np.median(tokens)), "mean": float(tokens.mean()),
            "types": [{"type": k, "votes": 100 * float((kind == k).mean()), "tokens": 100 * float(both[kind == k].sum() / both.sum())} for k in current.TYPES]}


def price_of_quality(use):
    """Each month: the cheapest listed model rated at least as high as the best model of the first month."""
    snap, share, last, rows = current.snapshots(use), use.share.to_numpy(), None, []
    first = next(iter(snap.values()))[0]
    ref = (first @ share).idxmax()
    for d, (r, c) in snap.items():
        rating, usd = r @ share, c @ share
        last = rating.get(ref, last)
        ok = usd[rating >= last]
        rows.append({"date": d, "usd_per_1k": float(ok.min()), "model": ok.idxmin(), "models": len(ok), "best_usd_per_1k": float(usd[rating.idxmax()]),
                     "best_model": rating.idxmax()})
    return {"reference": ref, "rows": rows}


def where_cheap_is_enough():
    """Points lost against the best single model, per model and prompt type, from the table the router uses."""
    b = joblib.load(ROOT / CFG["serving"]["bundle"])
    ids = np.flatnonzero(b["allowed"])
    ref = ids[b["table"][ids, 0].argmax()]
    gap = b["table"][ids] - b["table"][ref]
    points = 50 - 100 * expit(gap[:, [0]] + gap[:, 1:])
    names = b["tables"].models
    return {"reference": names[ref], "types": SEGMENTS,
            "models": [{"model": names[i], "usd_out": float(b["usd"][i, 1]), "lost": points[k].tolist()} for k, i in enumerate(ids)]}


def learn(job):
    task, share, fold = job
    d = load()
    fit, val = list(folds(d))[fold]
    groups = np.unique(d.group[fit])
    keep = np.random.default_rng(SEED).choice(groups, int(share * len(groups)), replace=False)
    best = json.loads((ARTIFACTS / f"tuning/{task}_lightgbm.json").read_text())
    some, (xv, yv) = fit[np.isin(d.group[fit], keep)], inputs(d, task, val)
    m = Model("lightgbm", task, best["best_params"]).fit(*inputs(d, task, some), xv, yv)
    return {"task": task, "share": share, "votes": len(some), "loss": float(loss(task, m.predict(xv), yv))}


def learning_curve():
    """Validation loss of LightGBM when it learns from part of the votes. The history inputs always use every earlier vote."""
    jobs = [(t, s, f) for t in TASKS for s in I["learning_shares"] for f in range(len(CFG["models"]["folds"]))]
    with ProcessPoolExecutor(4) as ex:
        done = pd.DataFrame(ex.map(learn, jobs))
    return done.groupby(["task", "share"]).mean().reset_index().to_dict("records")


def confidence():
    """How often the winner model names the right side, by how sure it is. Decided later votes only."""
    p = pd.read_parquet(ARTIFACTS / "predictions_preference.parquet")
    name = json.loads((ARTIFACTS / "router.json").read_text())["winner"]
    p = p[p.y != 0.5]
    chance = expit(p[name].to_numpy(float))
    sure, right = np.maximum(chance, 1 - chance), (chance > 0.5) == (p.y == 1)
    edges = I["confidence_bins"]
    return [{"from": lo, "to": hi, "votes": int(k.sum()), "share": 100 * float(k.mean()), "right": 100 * float(right[k].mean())}
            for lo, hi in zip(edges, [*edges[1:], 1.0]) if (k := (sure >= lo) & (sure < hi)).sum() >= CFG["evaluation"]["min_slice"]]


def main():
    v, x = segments.add_segments(sources.votes()), sources.extras()
    save("insights.json", {"taste": taste(v, x), "spend": spend(v), "price_of_quality": price_of_quality(current.usage()), "cheap_enough": where_cheap_is_enough(),
                           "confidence": confidence(), "learning_curve": learning_curve()})


if __name__ == "__main__":
    main()
