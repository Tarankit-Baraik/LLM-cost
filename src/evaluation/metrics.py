"""Metrics, curves and paired bootstrap intervals for both tasks."""
import numpy as np
from scipy.special import expit
from scipy.stats import gaussian_kde, norm
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from ..config import CFG, SEED
from ..models.families import log_loss

E = CFG["evaluation"]


def group_draws(group, draws, seed=SEED):
    """[draws, rows] resampling counts: whole groups are drawn with replacement."""
    _, g = np.unique(group, return_inverse=True)
    rng, m = np.random.default_rng(seed), g.max() + 1
    for _ in range(draws):
        yield np.bincount(rng.integers(0, m, m), minlength=m)[g]


def interval(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return [float(lo), float(hi)]


def mean_interval(per_row, group, draws=None):
    """Mean of a per-row number (or of paired differences) with a 95% interval over groups."""
    _, g = np.unique(group, return_inverse=True)
    total, count = np.bincount(g, per_row), np.bincount(g)
    rng, m = np.random.default_rng(SEED), len(count)
    pick = [rng.integers(0, m, m) for _ in range(draws or E["bootstrap_draws"])]
    return [float(np.mean(per_row)), *interval([total[i].sum() / count[i].sum() for i in pick])]


def density(x, points=200):
    """Gaussian kernel density: (positions, height)."""
    at = np.linspace(x.min(), x.max(), points)
    return at, gaussian_kde(x)(at)


# ---- preference ----
def confusion(margin, y, threshold=0.5):
    """Counts on decided votes. Positive means "A wins"."""
    hit, truth = expit(margin) >= threshold, y == 1
    return {"tp": int((hit & truth).sum()), "fp": int((hit & ~truth).sum()), "fn": int((~hit & truth).sum()), "tn": int((~hit & ~truth).sum())}


def rates(c):
    p, r = c["tp"] / max(c["tp"] + c["fp"], 1), c["tp"] / max(c["tp"] + c["fn"], 1)
    return {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-12), "accuracy": (c["tp"] + c["tn"]) / max(sum(c.values()), 1)}


def calibration_error(margin, y):
    p, n = expit(margin), E["calibration_bins"]
    b = np.minimum((p * n).astype(int), n - 1)
    return float(sum(abs(p[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in range(n) if (b == i).any()))


def classification(margin, y):
    """Log loss, Brier and calibration use every vote (a tie is 0.5). The rest use votes with a winner."""
    k = y != 0.5
    p = expit(margin)
    return {"log_loss": float(log_loss(margin, y).mean()), "roc_auc": roc_auc_score(y[k], margin[k]), "pr_auc": average_precision_score(y[k], margin[k]),
            **rates(confusion(margin[k], y[k])), "brier": float(np.mean((p - y) ** 2)), "calibration_error": calibration_error(margin, y)}


def auc_interval(margin, y, group):
    k = y != 0.5
    return interval([roc_auc_score(y[k], margin[k], sample_weight=w) for w in group_draws(group[k], E["auc_draws"])])


def _thin(*xs):
    i = np.unique(np.linspace(0, len(xs[0]) - 1, E["curve_points"]).astype(int))
    return [np.asarray(x)[i].round(5).tolist() for x in xs]


def curves(margin, y):
    """ROC, precision-recall, calibration, and cumulative gains with lift."""
    k = y != 0.5
    m, t = margin[k], y[k]
    fpr, tpr, _ = roc_curve(t, m)
    prec, rec, _ = precision_recall_curve(t, m)
    order = np.argsort(-m)
    gain = np.r_[0, np.cumsum(t[order])] / t.sum()
    share = np.arange(len(gain)) / len(t)
    p = expit(margin)
    b = np.digitize(p, np.quantile(p, np.linspace(0, 1, E["calibration_bins"] + 1))[1:-1])
    cal = [(p[b == i].mean(), y[b == i].mean(), int((b == i).sum())) for i in np.unique(b)]
    f, g = _thin(share, gain)
    return {"roc": dict(zip(("x", "y"), _thin(fpr, tpr))), "pr": dict(zip(("x", "y"), _thin(rec[::-1], prec[::-1]))),
            "calibration": {"x": [float(c[0]) for c in cal], "y": [float(c[1]) for c in cal], "votes": [c[2] for c in cal]},
            "gains": {"x": f, "y": g}, "lift": {"x": f[1:], "y": [b / a for a, b in zip(f[1:], g[1:])]}}


# ---- cost ----
def regression(pred, y, correction=1.0):
    """Errors on log tokens and on tokens. `correction` turns a typical (median) length into an expected one."""
    e, t, m = pred - y, np.expm1(y), np.expm1(pred)
    return {"rmse_log": float(np.sqrt(np.mean(e**2))), "mae_log": float(np.abs(e).mean()), "r2_log": float(1 - np.sum(e**2) / np.sum((y - y.mean()) ** 2)),
            "bias_log": float(e.mean()), "mae_tokens": float(np.abs(m - t).mean()), "rmse_tokens": float(np.sqrt(np.mean((m * correction - t) ** 2))),
            "mape_pct": float(100 * np.mean(np.abs(m - t) / np.maximum(t, 1))), "median_ape_pct": float(100 * np.median(np.abs(m - t) / np.maximum(t, 1))),
            "total_cost_error_pct": float(100 * (m.sum() * correction / t.sum() - 1))}


def qq(residual, points=200):
    """Normal Q-Q points: (expected under a normal curve, observed), both in standard deviations."""
    p = (np.arange(points) + 0.5) / points
    return norm.ppf(p), np.quantile((residual - residual.mean()) / residual.std(), p)
