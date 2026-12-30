"""What was known about each model at the start of each day.

Every table has one row per day; row d uses votes from days before d only. A vote therefore never sees itself, its own
day, or anything later. The same tables serve training, testing and the live form.
"""
import numpy as np

from ..config import CFG
from ..models import bradley_terry as bt

F = CFG["features"]


def _daily(day, n_days, shape, index, values):
    """Sums `values` into [day, *index], then shifts to totals over all earlier days (n_days + 1 rows)."""
    size = int(np.prod(shape))
    flat = np.ravel_multi_index(index, shape)
    t = np.bincount(day * size + flat, values, n_days * size).reshape(n_days, *shape)
    return np.concatenate([np.zeros((1, *shape)), np.cumsum(t, 0)])


def _window(total, w):
    """Totals over the last `w` days instead of over all earlier days."""
    d = np.arange(len(total))
    return total - total[np.maximum(d - w, 0)]


def _rate(wins, games, prior, k):
    return (wins + k * prior) / (games + k)


def _strength(pair_wins, pair_games):
    """Bradley-Terry strength per day from the win matrix so far. Centred on the average game."""
    n = pair_games.shape[1]
    a, b = np.divmod(np.arange(n * n), n)
    out = np.zeros(pair_games.shape[:2])
    for d in range(len(out)):
        g = pair_games[d].ravel()
        r = np.flatnonzero(g)
        if len(r):
            t = bt.fit(np.ones((len(r), 1)), a[r], b[r], pair_wins[d].ravel()[r] / g[r], n, 1, g[r])[:, 0]
            played = pair_games[d].sum(1) + pair_games[d].sum(0)
            out[d] = np.where(played > 0, t - np.average(t, weights=played), 0)
    return out


def _elo(day, a, b, y, n_days, n):
    r, out, k, scale = np.zeros(n), np.zeros((n_days + 1, n)), F["elo"]["k"], F["elo"]["scale"]
    ends = np.searchsorted(day, np.arange(n_days), side="right")
    start = 0
    for d in range(n_days):
        for i in range(start, ends[d]):
            step = k * (y[i] - 1 / (1 + 10 ** ((r[b[i]] - r[a[i]]) / scale)))
            r[a[i]] += step
            r[b[i]] -= step
        start = ends[d]
        out[d + 1] = r
    return out


def build(day, a, b, y, bad, seg, topic, len_a, len_b, fmt_a, fmt_b, n, n_seg, n_topic):
    """Tables indexed [day, model] (or [day, model, cell]). `day` must be sorted."""
    nd, S = int(day.max()) + 1, F["smoothing"]
    d2, m2 = np.r_[day, day], np.r_[a, b]
    y2, sg, tp = np.r_[y, 1 - y], np.r_[seg, seg], np.r_[topic, topic]
    ln, fm = np.log1p(np.r_[len_a, len_b]), np.log1p(np.r_[fmt_a, fmt_b])
    one = np.ones(len(d2))

    def tot(values, *extra, shape=()):
        return _daily(d2, nd, (n, *shape), (m2, *extra), values)

    games, wins = tot(one), tot(y2)
    rate = _rate(wins, games, 0.5, S["model"])
    t = {"h_games": np.log1p(games), "h_rate": rate, "h_bad": _rate(tot(np.r_[bad, bad]), games, 0.1, S["model"])}
    for w in F["windows"]:
        t[f"h_rate_{w}d"] = _rate(_window(wins, w), _window(games, w), rate, S["model"])
    w0 = F["windows"][0]
    lag = np.maximum(np.arange(nd + 1) - w0, 0)
    t["h_rate_lag"] = t[f"h_rate_{w0}d"][lag]  # the same rolling rate, one window earlier
    t["h_momentum"] = t[f"h_rate_{w0}d"] - t[f"h_rate_{F['windows'][-1]}d"]
    mean_len = _rate(tot(ln), games, 6.5, 5)
    t["h_len"] = mean_len
    t["h_fmt"] = _rate(tot(fm), games, 2.0, 5)
    pw, pg = _daily(day, nd, (n, n), (a, b), y), _daily(day, nd, (n, n), (a, b), np.ones(len(day)))
    t["h_bt"], t["h_bt_28d"] = _strength(pw, pg), _strength(_window(pw, F["windows"][-1]), _window(pg, F["windows"][-1]))
    t["h_elo"] = _elo(day, a, b, y, nd, n) / 100
    first = np.where(games > 0, np.arange(nd + 1)[:, None], nd + 1).min(0)
    t["h_age"] = np.log1p(np.maximum(np.arange(nd + 1)[:, None] - first, 0))
    cell = {}
    for name, ix, k, cells in (("te_seg", sg, "segment", n_seg), ("te_topic", tp, "topic", n_topic)):
        g = tot(one, ix, shape=(cells,))
        cell[name] = _rate(tot(y2, ix, shape=(cells,)), g, rate[..., None], S[k])
        if name == "te_seg":
            cell["te_len_seg"] = _rate(tot(ln, ix, shape=(cells,)), g, mean_len[..., None], S[k])
    won, met = pw + (pg - pw).transpose(0, 2, 1), pg + pg.transpose(0, 2, 1)
    h2h = _rate(won, met, 0.5, S["head_to_head"])
    return t, cell, h2h
