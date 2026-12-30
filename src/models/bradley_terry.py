"""The vote model. One estimator serves every policy: P(A beats B | x) = sigmoid(z(x) . (T[A] - T[B])).

z = [1] gives a plain leaderboard, z = segment dummies a per-segment one, z = embeddings a learned router.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit


def fit(z, a, b, y, n_models, ridge, w=None):
    """Weighted Bradley-Terry fit. Column 0 is barely penalised; the rest shrink toward it by `ridge`."""
    k = z.shape[1]
    w = np.ones(len(y)) if w is None else w
    pen = np.full(k, float(ridge))
    pen[0] = 1.0

    def loss(t):
        t = t.reshape(n_models, k)
        m = np.einsum("ij,ij->i", z, t[a] - t[b])
        g = (w * (expit(m) - y))[:, None] * z
        grad = np.stack([np.bincount(a, g[:, j], n_models) - np.bincount(b, g[:, j], n_models) for j in range(k)], 1)
        return -(w * (y * log_expit(m) + (1 - y) * log_expit(-m))).sum() + (pen * t**2).sum() / 2, (grad + pen * t).ravel()

    r = minimize(loss, np.zeros(n_models * k), jac=True, method="L-BFGS-B", options={"maxiter": 300})
    return r.x.reshape(n_models, k)


def log_loss(z, t, a, b, y):
    m = np.einsum("ij,ij->i", z, t[a] - t[b])
    return -(y * log_expit(m) + (1 - y) * log_expit(-m))
