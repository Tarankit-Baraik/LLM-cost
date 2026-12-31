"""Tunes every family on rolling time folds, refits on all training votes, and predicts the test period once.

python -m src.models.train tune   -> artifacts/tuning/*.json
python -m src.models.train fit    -> data/cache/models/*, artifacts/predictions_*.parquet, artifacts/training.json
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..config import ARTIFACTS, CACHE, CFG, SEED
from ..features.build import CELLS, load
from . import bradley_terry as bt
from .families import FAMILIES, Model, log_loss, loss

M, TASKS = CFG["models"], ("preference", "cost")
# Slowest first, so four workers finish together.
JOBS = [(t, f) for f in ("catboost", "lightgbm", "xgboost", "mlp", "linear") for t in ("cost", "preference")]


def save(name, obj):
    path = ARTIFACTS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float) + "\n")


def save_table(name, df):
    """Parquet with the bytes of each float split by position, which packs about a quarter smaller without losing a digit."""
    floats = list(df.select_dtypes("float"))
    df.to_parquet(ARTIFACTS / name, compression="zstd", use_dictionary=[c for c in df if c not in floats], use_byte_stream_split=floats)


def folds(d):
    """(fit rows, validation rows) inside the training period. Groups that reach the later part leave the earlier one."""
    tr = np.flatnonzero(d.train)
    for lo, hi in M["folds"]:
        fit, val = tr[:int(lo * len(tr))], tr[int(lo * len(tr)):int(hi * len(tr))]
        yield fit[~np.isin(d.group[fit], d.group[val])], val


def inputs(d, task, rows):
    """(inputs, target) for one task."""
    if task == "preference":
        return d.pair(rows), d.y[rows]
    x, y, _, _ = d.answers(rows)
    return x, y


# ---- tuning ----
def suggest(trial, space):
    out = {}
    for name, (lo, hi, log) in space.items():
        whole = isinstance(lo, int) and isinstance(hi, int)
        out[name] = trial.suggest_int(name, lo, hi, log=log) if whole else trial.suggest_float(name, lo, hi, log=log)
    return out


def tune(job):
    import optuna

    optuna.logging.set_verbosity(optuna.logging.ERROR)
    task, family = job
    path = ARTIFACTS / f"tuning/{task}_{family}.json"
    if path.exists():
        return job
    d = load()
    parts = [(*inputs(d, task, f), *inputs(d, task, v)) for f, v in folds(d)]

    def objective(trial):
        params, losses, trees = suggest(trial, M["search"][family]), [], []
        for i, (x, y, xv, yv) in enumerate(parts):
            m = Model(family, task, params).fit(x, y, xv, yv)
            losses.append(loss(task, m.predict(xv), yv))
            trees.append(m.trees or 0)
            trial.report(float(np.mean(losses)), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("trees", int(np.median(trees)))
        trial.set_user_attr("fold_losses", losses)
        return float(np.mean(losses))

    # A trial stops early only if its first fold is worse than three quarters of the trials before it.
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=6),
                                pruner=optuna.pruners.PercentilePruner(75, n_startup_trials=5))
    start = time.time()
    study.optimize(objective, n_trials=M["trials"][family])
    done = [t for t in study.trials if t.value is not None and t.state.name == "COMPLETE"]
    weight = optuna.importance.get_param_importances(study) if len(M["search"][family]) > 1 and len(done) > 3 else {}
    save(f"tuning/{task}_{family}.json", {
        "task": task, "family": family, "seconds": round(time.time() - start, 1), "best_loss": study.best_value, "best_params": study.best_params,
        "trees": study.best_trial.user_attrs["trees"], "fold_losses": study.best_trial.user_attrs["fold_losses"], "importance": weight,
        "trials": [{"number": t.number, "loss": t.value, "state": t.state.name.lower(), "params": t.params} for t in study.trials]})
    return job


# ---- Bradley-Terry baselines ----
def bt_inputs(d):
    """Design matrices of the version 1 models, rebuilt from the version 2 features."""
    one, cell = np.ones((len(d.v), 1)), np.eye(len(CELLS))[d.cell]
    pcs = d.ctx.filter(like="pc_").to_numpy(float)
    return {"bt_leaderboard": one, "bt_prompt_type": np.c_[one, cell], "bt_embedding": np.c_[one, cell, pcs]}


def bt_margin(d, z, fit, rows, ridge):
    t = bt.fit(z[fit], d.a[fit], d.b[fit], d.y[fit], len(d.models), ridge)
    return np.einsum("ij,ij->i", z[rows], t[d.a[rows]] - t[d.b[rows]])


def baselines(d, val_rows, test_rows):
    """Out-of-fold validation and test margins of every baseline, with the ridge chosen on validation."""
    val, test, info = {}, {}, {}
    tr, parts = np.flatnonzero(d.train), list(folds(d))
    for name, z in bt_inputs(d).items():
        tried = {}
        for r in ([1] if z.shape[1] == 1 else M["bt_ridges"]):
            tried[r] = np.concatenate([bt_margin(d, z, f, v, r) for f, v in parts])
        best = min(tried, key=lambda r: log_loss(tried[r], d.y[val_rows]).mean())
        start = time.process_time()
        val[name], test[name] = tried[best], bt_margin(d, z, tr, test_rows, best)
        info[name] = {"params": {"ridge": best}, "fit_seconds": round(time.process_time() - start, 2)}
    # Refitted every morning on all votes so far. No other parameter.
    val["bt_daily"], test["bt_daily"] = d.pair(val_rows).h_bt.to_numpy(float), d.pair(test_rows).h_bt.to_numpy(float)
    info["bt_daily"] = {"params": {}, "fit_seconds": None}
    return val, test, info


# ---- blend ----
def blend_weights(margins, y):
    """Non-negative weights on the margins. They need not sum to one, so they also calibrate."""
    x = np.asarray(margins)
    r = minimize(lambda w: log_loss(w @ x, y).mean(), np.full(len(x), 1 / len(x)), bounds=[(0, None)] * len(x), method="L-BFGS-B")
    return r.x


# ---- final fit ----
def fit_one(job):
    """Out-of-fold validation predictions, then one refit on all training votes and one pass over the test votes."""
    task, family = job
    d, best = load(), json.loads((ARTIFACTS / f"tuning/{task}_{family}.json").read_text())
    trees = best["trees"] or None
    val = np.concatenate([Model(family, task, best["best_params"], trees).fit(*inputs(d, task, f)).predict(inputs(d, task, v)[0])
                          for f, v in folds(d)])
    x, y = inputs(d, task, np.flatnonzero(d.train))
    start = time.process_time()  # CPU time on one thread, so other jobs on the machine do not count
    m = Model(family, task, best["best_params"], trees).fit(x, y)
    seconds = time.process_time() - start
    test = m.predict(inputs(d, task, np.flatnonzero(d.test))[0])
    (CACHE / "models").mkdir(exist_ok=True)
    path = CACHE / f"models/{task}_{family}.joblib"
    joblib.dump(m, path, compress=3)
    return task, family, val, test, {"params": {**best["best_params"], "trees": trees}, "fit_seconds": round(seconds, 2),
                                     "size_mb": round(path.stat().st_size / 1e6, 2)}


def latency(d, task, family):
    """Milliseconds for one prediction, one row at a time. Run while nothing else does."""
    m, took = joblib.load(CACHE / f"models/{task}_{family}.joblib"), []
    x, _ = inputs(d, task, np.flatnonzero(d.test)[:CFG["evaluation"]["latency_runs"]])
    for i in range(len(x)):
        row, t = x.iloc[[i]], time.perf_counter()
        m.predict(row)
        took.append(1000 * (time.perf_counter() - t))
    return {"latency_ms_p50": round(float(np.median(took)), 3), "latency_ms_p95": round(float(np.percentile(took, 95)), 3)}


def main_fit():
    d = load()
    val_rows, test_rows = np.concatenate([v for _, v in folds(d)]), np.flatnonzero(d.test)
    with ProcessPoolExecutor(4) as ex:
        done = list(ex.map(fit_one, JOBS))
    for task, family, _, _, extra in done:
        extra |= latency(d, task, family)
    info = {"preference": {}, "cost": {}}
    val, test, info["preference"] = baselines(d, val_rows, test_rows)
    order = [f for f in FAMILIES]
    got = {(t, f): (v, te, i) for t, f, v, te, i in done}
    for f in order:
        val[f], test[f], info["preference"][f] = got["preference", f]
    # The blend is scored on folds its weights never saw; its final weights use all of them.
    y, x = d.y[val_rows], np.stack([val[f] for f in order])
    fold = np.repeat(np.arange(len(M["folds"])), [len(v) for _, v in folds(d)])
    w = blend_weights(x, y)
    val["blend"] = np.concatenate([blend_weights(x[:, fold != i], y[fold != i]) @ x[:, fold == i] for i in range(len(M["folds"]))])
    test["blend"] = w @ np.stack([test[f] for f in order])
    info["preference"]["blend"] = {"params": dict(zip(order, w.round(4))), "fit_seconds": None}
    pd.DataFrame({"row": val_rows, "fold": fold, **val}).to_parquet(CACHE / "val_preference.parquet")
    pd.DataFrame({"row": test_rows, **test}).to_parquet(CACHE / "test_preference.parquet")

    for part, rows in (("val", val_rows), ("test", test_rows)):
        # Folds are consecutive, but answers() lists all A sides first, so rebuild in the order fit_one used.
        chunks = [v for _, v in folds(d)] if part == "val" else [rows]
        got_rows = [d.answers(c) for c in chunks]
        x = pd.concat([g[0][["h_len", "te_len_seg"]] for g in got_rows], ignore_index=True)
        out = {"row": np.concatenate([g[2] for g in got_rows]), "model": np.concatenate([g[3] for g in got_rows]),
               "y": np.concatenate([g[1] for g in got_rows]), "model_average": x.h_len.to_numpy(float), "model_and_type_average": x.te_len_seg.to_numpy(float)}
        for f in order:
            out[f] = got["cost", f][0 if part == "val" else 1]
        pd.DataFrame(out).to_parquet(CACHE / f"{part}_cost.parquet")
    for f in order:
        info["cost"][f] = got["cost", f][2]
    save("training.json", info)


if __name__ == "__main__":
    if sys.argv[1] == "tune":
        load()  # builds the features once, before four processes need them
        with ProcessPoolExecutor(4) as ex:
            for job in ex.map(tune, JOBS):
                print("tuned", *job, flush=True)
    else:
        main_fit()
