"""Routing policies and their evaluation on held-out votes."""
import numpy as np
from scipy.special import expit

from ..features import prompt as q

PER_1K = 1000 / 1e6  # tokens * USD per 1M tokens -> USD per 1,000 prompts


class Market:
    """Token use from training votes combined with one day's prices. Costs are USD per 1,000 prompts."""

    def __init__(self, df, a, b, models, hidden, train):
        self.models, n = models, len(models)
        seg = (df.seg + "/" + df.lang).map({s: i for i, s in enumerate(q.SEGMENTS)}).to_numpy()
        self.seg, self.tokens_in = seg, (df.in_a + df.in_b).to_numpy() / 2
        t = np.flatnonzero(train)
        idx = np.r_[a[t], b[t]] * len(q.SEGMENTS) + np.r_[seg[t], seg[t]]
        out = np.r_[df.out_a.to_numpy()[t], df.out_b.to_numpy()[t]].astype(float)
        size = n * len(q.SEGMENTS)
        cnt = np.bincount(idx, minlength=size).reshape(n, -1)
        tot = np.bincount(idx, out, size).reshape(n, -1)
        overall = tot.sum(1, keepdims=True) / np.maximum(cnt.sum(1, keepdims=True), 1)
        self.out = (tot + 50 * overall) / (cnt + 50) * hidden[:, None]  # small cells lean on the model's average

    def cost(self, usd_in, usd_out):
        """Expected cost of every candidate on every prompt."""
        return (self.tokens_in[:, None] * usd_in + self.out[:, self.seg].T * usd_out) * PER_1K


def points(z, t, ref):
    """Expected win rate against the reference model on each prompt, in points (50 = equal)."""
    s = z @ t.T
    return 100 * expit(s - s[:, [ref]])


def route(gain, cost, lam, allowed):
    """Per prompt, the allowed model with the best quality minus lambda times cost."""
    return np.where(allowed, gain - lam * cost, -np.inf).argmax(1)


def lambda_for_loss(gain, cost, allowed, rows, limit):
    """Largest lambda (cheapest setting) whose expected quality loss on `rows` stays within `limit` points."""
    g, c = gain[np.ix_(rows, allowed)], cost[np.ix_(rows, allowed)]
    at, lo, hi = np.arange(len(rows)), 0.0, 1.0

    def fits(lam):
        return 50 - g[at, (g - lam * c).argmax(1)].mean() <= limit

    while hi < 1e4 and fits(hi):
        lo, hi = hi, hi * 2
    for _ in range(25):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if fits(mid) else (lo, mid)
    return lo


class Evaluator:
    """Scores a policy as if it were one more player in the arena.

    Within a week the arena picks models at random, so the votes where a policy's choice happened to play are a random
    sample of its games. Each game is weighted by one over how often that model played that week. Every bootstrap draw resamples whole
    groups and is shared by all policies, so differences between policies are paired.
    """

    def __init__(self, a, b, y, strength, spend_a, spend_b, group, week, n_models, weight=None, draws=1000, seed=0):
        self.a, self.b, self.y, self.s = a, b, y, strength
        self.spend_a, self.spend_b = spend_a, spend_b
        self.week = np.unique(week, return_inverse=True)[1]
        games = np.zeros((self.week.max() + 1, n_models))
        np.add.at(games, (self.week, a), 1)
        np.add.at(games, (self.week, b), 1)
        self.freq = games / np.bincount(self.week)[:, None]
        self.weight = np.ones(len(a)) if weight is None else weight
        _, g = np.unique(group, return_inverse=True)
        rng = np.random.default_rng(seed)
        m = g.max() + 1
        boot = np.stack([np.bincount(rng.integers(0, m, m), minlength=m) for _ in range(draws)], 1)
        self.boot = np.c_[np.ones(m), boot].astype(np.float32)[g]  # column 0 is the real sample

    def score(self, pick):
        """(strength, cost) of a policy; element 0 is the estimate, the rest are bootstrap draws."""
        ha, hb = pick == self.a, pick == self.b
        r = np.flatnonzero(ha | hb)
        win = np.where(ha, self.y, 1 - self.y)[r]
        opp = self.s[np.where(ha, self.b, self.a)[r]]
        w = (self.weight[r] / self.freq[self.week[r], pick[r]])[:, None] * self.boot[r]
        t = np.zeros(w.shape[1])
        for _ in range(12):  # Newton steps on a one-parameter logistic fit
            p = expit(t - opp[:, None])
            t += np.clip((w * (win[:, None] - p)).sum(0) / (w * p * (1 - p)).sum(0), -1, 1)
        spend = np.where(ha, self.spend_a, self.spend_b)[r]
        return t, (w * spend[:, None]).sum(0) / w.sum(0), len(r)


def ci(x):
    lo, hi = np.percentile(x[1:], [2.5, 97.5])
    return [round(float(v), 3) for v in (x[0], lo, hi)]


def compare(score, ref):
    """Quality loss in points and cost saved in percent, both against the reference policy."""
    loss = 50 - 100 * expit(score[0] - ref[0])
    return {"loss": ci(loss), "saved_pct": ci(100 * (1 - score[1] / ref[1])), "usd_per_1k": ci(score[1]), "votes": score[2]}
