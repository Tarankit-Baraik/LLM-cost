"""Five model families behind one interface, for both tasks.

Preference models return a margin (log odds that A wins). Cost models return log(1 + tokens per answer).
Every preference margin is made antisymmetric: swapping A and B flips its sign exactly.
"""
import numpy as np
import pandas as pd
from scipy.special import expit, log_expit

from ..config import CFG, SEED
from ..features.build import flip

M = CFG["models"]
FAMILIES = ["linear", "lightgbm", "xgboost", "catboost", "mlp"]
TREES = ["lightgbm", "xgboost", "catboost"]


def log_loss(margin, y):
    """Per row. `y` may be 0.5 for a tie."""
    return -(y * log_expit(margin) + (1 - y) * log_expit(-margin))


def loss(task, pred, y):
    """The number each family is selected on: log loss, or RMSE on log tokens."""
    return float(log_loss(pred, y).mean() if task == "preference" else np.sqrt(np.mean((pred - y) ** 2)))


def _hard_labels(x, y):
    """Classifiers that need 0/1 labels see a tie as half a win and half a loss."""
    tie = np.flatnonzero(y == 0.5)
    rows = np.r_[np.arange(len(y)), tie]
    label = np.r_[np.where(y == 0.5, 1, y), np.zeros(len(tie))]
    w = np.where(np.r_[y, y[tie]] == 0.5, 0.5, 1.0)
    return x[rows], label.astype(int), w


class Model:
    def __init__(self, family, task, params=None, trees=None, threads=1, seed=SEED):
        self.family, self.task, self.params, self.trees = family, task, dict(params or {}), trees
        self.threads, self.seed = threads, seed

    # ---- inputs ----
    def _use(self, x):
        """A linear model without intercept is antisymmetric if it only sees columns that flip."""
        if self.family == "linear" and self.task == "preference":
            return x.loc[:, ~x.columns.str.startswith(("ps_", "pt_", "pc_", "tm_"))]
        return x

    def _scale(self, x):
        z = (np.nan_to_num(x.to_numpy(np.float32), nan=0.0) - self.mean) / self.std
        return np.clip(z, -8, 8)

    # ---- training ----
    def fit(self, x, y, x_val=None, y_val=None):
        x = self._use(x)
        self.columns = list(x.columns)
        if x_val is not None:
            x_val = x_val[self.columns]
        getattr(self, f"_fit_{'net' if self.family in ('linear', 'mlp') else self.family}")(x, np.asarray(y), x_val, y_val)
        return self

    def _fit_net(self, x, y, x_val, y_val):
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.neural_network import MLPClassifier, MLPRegressor

        raw, p, pref = np.nan_to_num(x.to_numpy(np.float32), nan=0.0), self.params, self.task == "preference"
        # Preference columns are differences, so their natural centre is zero.
        self.mean = np.zeros(raw.shape[1], np.float32) if pref else raw.mean(0)
        self.std = np.sqrt(((raw - self.mean) ** 2).mean(0)) + 1e-6
        z, w = self._scale(x), None
        if pref:
            z, y, w = _hard_labels(z, y)
        if self.family == "linear":
            a = p.get("alpha", 1e-4)
            self.m = (LogisticRegression(C=1 / (a * len(y)), fit_intercept=False, max_iter=500) if pref else Ridge(alpha=a * len(y)))
            self.m.fit(z, y, sample_weight=w)
        else:
            net = MLPClassifier if pref else MLPRegressor
            self.m = net(hidden_layer_sizes=(int(p.get("width", 32)),) * int(p.get("layers", 1)), alpha=p.get("alpha", 1.0), batch_size=512,
                         learning_rate_init=p.get("learning_rate", 1e-3), max_iter=1, warm_start=True, random_state=self.seed)
            # One epoch at a time, keeping the best on validation; a final fit reuses that epoch count.
            import copy
            import warnings
            best, wait = (np.inf, None, 0), 0
            for epoch in range(1, (self.trees or M["max_epochs"]) + 1):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self.m.fit(z, y, sample_weight=w)
                if x_val is None:
                    continue
                now = loss(self.task, self.predict(x_val), y_val)
                if now < best[0] - 1e-6:
                    best, wait = (now, copy.deepcopy(self.m), epoch), 0
                elif (wait := wait + 1) >= 3:
                    break
            if x_val is not None:
                self.m, self.trees = best[1], best[2]

    def _fit_lightgbm(self, x, y, x_val, y_val):
        import lightgbm as lgb
        p = {"objective": "cross_entropy" if self.task == "preference" else "regression", "verbosity": -1, "bagging_freq": 1,
             "num_threads": self.threads, "seed": self.seed, "deterministic": True, "force_row_wise": True, **self.params}
        train = lgb.Dataset(x, y, free_raw_data=False)
        kw = {} if x_val is None else {"valid_sets": [lgb.Dataset(x_val, y_val, reference=train)],
                                       "callbacks": [lgb.early_stopping(M["early_stopping"], verbose=False)]}
        self.m = lgb.train(p, train, self.trees or M["max_trees"], **kw)
        self.trees = self.m.best_iteration or self.m.num_trees()

    def _fit_xgboost(self, x, y, x_val, y_val):
        import xgboost as xgb
        p = {"objective": "binary:logistic" if self.task == "preference" else "reg:squarederror", "tree_method": "hist",
             "nthread": self.threads, "seed": self.seed, "base_score": 0.5 if self.task == "preference" else float(np.mean(y)), **self.params}
        kw = {} if x_val is None else {"evals": [(xgb.DMatrix(x_val, y_val), "v")], "early_stopping_rounds": M["early_stopping"]}
        self.m = xgb.train(p, xgb.DMatrix(x, y), self.trees or M["max_trees"], verbose_eval=False, **kw)
        self.trees = self.m.best_iteration + 1 if x_val is not None else self.trees or M["max_trees"]

    def _fit_catboost(self, x, y, x_val, y_val):
        import catboost as cb
        p = {"loss_function": "CrossEntropy" if self.task == "preference" else "RMSE", "thread_count": self.threads, "verbose": False,
             "random_seed": self.seed, "allow_writing_files": False, "iterations": self.trees or M["max_trees"], "border_count": 64,
             "bootstrap_type": "Bernoulli", "subsample": 0.7, **self.params}
        self.m = cb.CatBoost(p)
        kw = {} if x_val is None else {"eval_set": cb.Pool(x_val, y_val), "early_stopping_rounds": M["early_stopping"]}
        self.m.fit(cb.Pool(x, y), **kw)
        self.trees = self.m.tree_count_

    # ---- prediction ----
    def _raw(self, x):
        n = (0, self.trees)
        if self.family in ("linear", "mlp"):
            z = self._scale(x)
            if self.family == "linear":
                return self.m.decision_function(z) if self.task == "preference" else self.m.predict(z)
            if self.task == "cost":
                return self.m.predict(z)
            p = np.clip(self.m.predict_proba(z)[:, 1], 1e-6, 1 - 1e-6)
            return np.log(p / (1 - p))
        if self.family == "lightgbm":
            return self.m.predict(x, raw_score=True, num_iteration=self.trees, num_threads=self.threads)
        if self.family == "xgboost":
            import xgboost as xgb
            return self.m.predict(xgb.DMatrix(x), output_margin=True, iteration_range=n).astype(float)
        return self.m.predict(x, prediction_type="RawFormulaVal", ntree_end=self.trees, thread_count=self.threads)

    def predict(self, x):
        x = x[self.columns]
        return (self._raw(x) - self._raw(flip(x))) / 2 if self.task == "preference" else self._raw(x)

    def _raw_shap(self, x):
        """Exact SHAP values; the last column is the base value."""
        if self.family == "lightgbm":
            return self.m.predict(x, pred_contrib=True, num_iteration=self.trees, num_threads=self.threads)
        if self.family == "xgboost":
            import xgboost as xgb
            return self.m.predict(xgb.DMatrix(x), pred_contribs=True, iteration_range=(0, self.trees)).astype(float)
        if self.family == "catboost":
            import catboost as cb
            return self.m.get_feature_importance(cb.Pool(x), type="ShapValues", thread_count=self.threads)
        if self.family == "linear":
            coef = np.ravel(self.m.coef_)
            return np.c_[self._scale(x) * coef, np.full(len(x), float(np.ravel(self.m.intercept_)[0]) if self.task == "cost" else 0.0)]
        raise ValueError("no exact contributions for a neural network; see permutation importance")

    def contributions(self, x):
        """One column per input plus `base`; each row sums to predict()."""
        x = x[self.columns]
        s = self._raw_shap(x)
        if self.task == "preference":
            s = (s - self._raw_shap(flip(x))) / 2
        return pd.DataFrame(s, columns=[*self.columns, "base"], index=x.index)


def probability(margin):
    return expit(margin)
