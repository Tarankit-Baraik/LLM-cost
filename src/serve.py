"""Live predictions. The dashboard and the API both call these two functions, so they cannot disagree."""
import json
from datetime import datetime, timezone
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from .config import ARTIFACTS, CFG, ROOT
from .features.build import CELLS, prompt_shape
from .labels import label
from .features.prompt import SEGMENTS, encode

S, C, SIDE = CFG["serving"], CFG["current_models"], (1 - CFG["models"]["interval"]) / 2


@lru_cache(1)
def bundle():
    return joblib.load(ROOT / S["bundle"])


@lru_cache(1)
def current():
    """Models on sale now. A file of its own, so the monthly refresh does not touch the trained models."""
    return pd.read_parquet(ARTIFACTS / "current_models.parquet")


@lru_cache(1)
def votes_2026():
    """How the published ratings did on real votes."""
    return json.loads((ARTIFACTS / "votes_2026.json").read_text())["checks"]["before the votes"]


def models():
    """Every model that can be compared, with whether the router may pick it."""
    b = bundle()
    return pd.DataFrame({"model": b["tables"].models, "routable": b["allowed"], "usd_in": b["usd"][:, 0], "usd_out": b["usd"][:, 1]})


class Request:
    """One prompt turned into model inputs."""

    def __init__(self, prompt, turns=1, input_tokens=None, when=None):
        prompt = prompt.strip()
        if not prompt or len(prompt) > S["max_prompt_chars"]:
            raise ValueError(f"The prompt must have 1 to {S['max_prompt_chars']} characters.")
        if not 1 <= turns <= S["max_turns"]:
            raise ValueError(f"Turns must be between 1 and {S['max_turns']}.")
        if input_tokens is not None and input_tokens < 1:
            raise ValueError("Input tokens must be at least 1.")
        self.b = b = bundle()
        when = pd.Timestamp(when or datetime.now(timezone.utc).replace(tzinfo=None))
        text = [prompt[:CFG["data"]["prompt_chars"]]]  # models were trained on prompts cut here
        cols, self.cell, self.topic = b["encoder"].transform(text, encode(text))
        self.ctx = pd.concat([prompt_shape(text, np.array([len(prompt)]), np.array([turns]), [when]), cols], axis=1)
        self.kind, lang = CELLS[self.cell[0]].split("/")
        self.english = lang == "en"
        self.input_tokens = input_tokens or max(1, round(len(prompt) * b["tokens_per_char"][lang]))

    def rows(self, n):
        ctx = self.ctx.iloc[np.zeros(n, int)].reset_index(drop=True)
        return ctx, np.zeros(n, int), np.repeat(self.cell, n), np.repeat(self.topic, n)

    def margin(self, a, b):
        """(log odds that a beats b, model inputs)"""
        x = self.b["tables"].pair(*self.rows(len(a)), np.asarray(a), np.asarray(b))
        return sum(self.b["weights"][f] * m.predict(x) for f, m in self.b["preference"].items()), x

    def tokens(self, m):
        """Visible output tokens of one answer: (expected, low, high)."""
        p = self.b["cost"].predict(self.b["tables"].single(*self.rows(len(m)), np.asarray(m)))
        lo, hi = self.b["cost_limits"]
        return np.maximum(np.expm1(p) * self.b["cost_correction"], 1), np.maximum(np.expm1(p + lo), 0), np.expm1(p + hi)

    def usd(self, m, tokens):
        """Cost per 1,000 answers, hidden reasoning tokens included."""
        price, hidden = self.b["usd"][m], self.b["hidden"][m]
        return (self.input_tokens * price[:, 0] + tokens * hidden * price[:, 1]) / 1000


def _number(x):
    return None if np.isnan(x) else float(x)


def predict(prompt, model_a, model_b, turns=1, input_tokens=None, when=None):
    """Which of two models will a person prefer, how long will each answer be, and why."""
    names = bundle()["tables"].models
    for m in (model_a, model_b):
        if m not in names:
            raise ValueError(f"Unknown model: {m}")
    if model_a == model_b:
        raise ValueError("Choose two different models.")
    r, ix = Request(prompt, turns, input_tokens, when), np.array([names.index(model_a), names.index(model_b)])
    margin, x = r.margin(ix[:1], ix[1:])
    refits = np.array([m.predict(x)[0] for m in r.b["bags"]])
    low, high = margin[0] + np.quantile(refits - refits.mean(), [SIDE, 1 - SIDE])
    s = r.b["explainer"].contributions(x).iloc[0].drop("base")
    top = s.abs().sort_values(ascending=False).index[:S["top_features"]]
    expected, lo, hi = r.tokens(ix)
    usd = r.usd(ix, expected)
    return {
        "probability_a": float(expit(margin[0])), "interval": [float(expit(low)), float(expit(high))], "interval_level": CFG["models"]["interval"],
        "model": r.b["names"]["winner"], "prompt_type": r.kind, "english": r.english, "topic": f"{r.topic[0]:02d}", "input_tokens": r.input_tokens,
        "answers": [{"model": names[m], "expected_tokens": float(expected[i]), "tokens_low": float(lo[i]), "tokens_high": float(hi[i]),
                     "usd_per_1k_answers": _number(usd[i])} for i, m in enumerate(ix)],
        "explanation": {"model": r.b["names"]["explainer"], "log_odds": float(s.sum()), "probability_a": float(expit(s.sum())),
                        "contributions": [{"feature": f, "label": label(f), "value": _number(x[f].iloc[0]), "log_odds": float(s[f])} for f in top]
                        + [{"feature": "rest", "label": label("rest"), "value": None, "log_odds": float(s.drop(top).sum())}]}}


def recommend(prompt, max_loss=CFG["routing"]["main_limit"], pool="2025", turns=1, input_tokens=None, hidden_ratio=None, when=None):
    """The model to use for a prompt, given how many points of quality may be lost against the best single model."""
    if pool not in ("2025", "2026"):
        raise ValueError("Pool must be 2025 or 2026.")
    if hidden_ratio is not None and pool == "2025":
        raise ValueError("hidden_ratio applies to the 2026 pool only. The 2025 pool uses the ratios it was tested with.")
    if hidden_ratio is not None and not 1 <= hidden_ratio <= S["max_hidden_ratio"]:
        raise ValueError(f"hidden_ratio must be between 1 and {S['max_hidden_ratio']}.")
    r = Request(prompt, turns, input_tokens, when)
    return _tested(r, max_loss) if pool == "2025" else _current(r, max_loss, hidden_ratio or S["hidden_ratio"])


def _tested(r, max_loss):
    """The policy scored on later votes: best quality minus lambda times cost, at the tested lambda."""
    b, names = r.b, r.b["tables"].models
    if f"{max_loss:g}" not in b["lambdas"]:
        raise ValueError(f"max_loss must be one of {', '.join(b['lambdas'])} for the 2025 pool: only those settings were tested.")
    ids = np.flatnonzero(b["allowed"])
    ref = ids[b["table"][ids, 0].argmax()]
    if b["use_new_models"]:
        points, (tokens, _, _) = 100 * expit(r.margin(ids, np.full(len(ids), ref))[0]), r.tokens(ids)
    else:
        at = SEGMENTS.index(f"{r.kind}/{'en' if r.english else 'other'}")
        points = 100 * expit((b["table"][ids] - b["table"][ref]) @ np.r_[1.0, np.eye(len(SEGMENTS))[at]])
        tokens = b["table_tokens"][ids, at]
    points[ids == ref] = 50.0
    cost = r.usd(ids, tokens)
    table = pd.DataFrame({"model": [names[i] for i in ids], "quality_points_against_best": points - 50, "expected_tokens": tokens, "usd_per_1k_answers": cost})
    return _answer(r, table, (points - b["lambdas"][f"{max_loss:g}"] * cost).argmax(), int(np.flatnonzero(ids == ref)[0]), max_loss,
                   f"Tested on later votes. Prices of {CFG['routing']['decision_date']}." + ("" if b["use_new_models"] else " Token counts are averages for this prompt type."),
                   "new models" if b["use_new_models"] else "prompt-type table (v1)")


def _current(r, max_loss, hidden_ratio):
    """Cheapest model whose published rating is within the limit."""
    if not 0 <= max_loss <= 50:
        raise ValueError("max_loss must be between 0 and 50 for the 2026 pool.")
    t, check = current(), votes_2026()
    t = t.dropna(subset=[C["categories"][r.kind]]).reset_index(drop=True)
    rating = t[C["categories"][r.kind]]
    # Nobody has published answer lengths for these models, so all get the average length predicted for this prompt.
    tokens = r.tokens(np.flatnonzero(r.b["allowed"]))[0].mean()
    cost = (r.input_tokens * t.usd_in + tokens * np.where(t.reasoning, hidden_ratio, 1) * t.usd_out) / 1000
    points = 100 * expit((rating - rating.max()) * np.log(10) / 400) - 50
    table = pd.DataFrame({"model": t.model, "quality_points_against_best": points, "expected_tokens": tokens, "usd_per_1k_answers": cost})
    return _answer(r, table, int(cost.where(points >= -max_loss).argmin()), int(points.argmax()), max_loss,
                   f"Based on ratings published by LMArena on {t.ratings_date[0]} and prices of {t.price_date[0]}. On {check['votes']:,} website-building votes from July 2026, "
                   f"real quality gaps were {check['slope'][0]:.1f} times as large as ratings say, so you may lose more than shown.", "published ratings")


def _answer(r, table, pick, best, max_loss, basis, method):
    p, q = table.iloc[pick], table.iloc[best]
    return {"model": p.model, "best_single_model": q.model, "saving_pct": float(100 * (1 - p.usd_per_1k_answers / q.usd_per_1k_answers)), "max_loss": max_loss,
            "prompt_type": r.kind, "english": r.english, "input_tokens": r.input_tokens, "method": method, "basis": basis,
            "candidates": table.sort_values("quality_points_against_best", ascending=False).to_dict("records")}
