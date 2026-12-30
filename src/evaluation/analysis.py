"""Compares every model, then explains the winners: ablation, slices, error clusters, SHAP and permutation importance.

Winners are picked on validation loss. The test period is only reported on.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from ..config import ARTIFACTS, CACHE, CFG, SEED
from ..features.build import CELLS, F, group_columns, load, provider
from ..models.families import FAMILIES, TREES, Model, log_loss, loss
from ..models.train import folds, inputs, save
from . import metrics as mt

E = CFG["evaluation"]
NAMES = {"bt_leaderboard": "Leaderboard, frozen", "bt_prompt_type": "Prompt-type table (v1)", "bt_embedding": "Embedding router (v1)",
         "bt_daily": "Leaderboard, refitted daily", "model_average": "Model average", "model_and_type_average": "Model and prompt-type average",
         "linear": "Linear", "lightgbm": "LightGBM", "xgboost": "XGBoost", "catboost": "CatBoost", "mlp": "Neural network", "blend": "Blend of five"}
BASELINES = {"preference": ["bt_leaderboard", "bt_prompt_type", "bt_embedding", "bt_daily"], "cost": ["model_average", "model_and_type_average"]}


def table(task, part):
    return pd.read_parquet(CACHE / f"{part}_{task}.parquet")


def models_in(task):
    return BASELINES[task] + FAMILIES + (["blend"] if task == "preference" else [])


def row_loss(task, pred, y):
    return log_loss(pred, y) if task == "preference" else (pred - y) ** 2


def pick(task):
    """(winner, reference baseline, best tree model), all by validation loss."""
    v = table(task, "val")
    y = v.y.to_numpy() if task == "cost" else load().y[v.row]
    # Mean of the fold losses, the same number tuning minimised.
    fold = v.fold if "fold" in v else pd.Series(np.searchsorted([f[1][-1] for f in folds(load())], v.row))
    val = {m: float(np.mean([loss(task, v[m][fold == i].to_numpy(), y[fold == i]) for i in range(len(CFG["models"]["folds"]))])) for m in models_in(task)}
    best = lambda names: min(names, key=val.get)
    new = [m for m in val if m not in BASELINES[task]]
    return best(new), best(BASELINES[task]), best(TREES), val


def compare(task):
    d, t = load(), table(task, "test")
    winner, ref, tree, val = pick(task)
    y = t.y.to_numpy() if task == "cost" else d.y[t.row]
    group, info = d.group[t.row], json.loads((ARTIFACTS / "training.json").read_text())[task]
    base, rows = row_loss(task, t[ref].to_numpy(), y), []
    for m in models_in(task):
        p = t[m].to_numpy(float)
        r = {"model": m, "name": NAMES[m], "baseline": m in BASELINES[task], "validation_loss": val[m]}
        if task == "preference":
            r |= mt.classification(p, y) | {"roc_auc_interval": mt.auc_interval(p, y, group)}
        else:
            cal = table(task, "val")
            fix = float(np.mean(np.expm1(cal.y)) / np.mean(np.expm1(cal[m])))  # typical length -> expected length, set on validation
            r |= mt.regression(p, y, fix) | {"length_correction": fix}
        # Positive = better than the reference baseline.
        r["gain_over_baseline"] = mt.mean_interval(base - row_loss(task, p, y), group)
        rows.append(r | {k: v for k, v in info.get(m, {}).items()})
    w = next(r for r in rows if r["model"] == winner)
    return {"task": task, "test_rows": len(t), "winner": winner, "reference": ref, "best_tree": tree, "beats_baseline": w["gain_over_baseline"][1] > 0,
            "models": rows}


# ---- slices ----
def slice_labels(d, rows, pair=True):
    """Readable groups for error analysis. May use facts known only afterwards; nothing here is a model input."""
    v, kind = d.v.iloc[rows], np.array([c.split("/")[0] for c in CELLS])
    chars = pd.cut(v.chars, [0, 40, 120, 400, 1500, np.inf], labels=["1-40", "41-120", "121-400", "401-1500", "over 1500"]).astype(str)
    out = {"Prompt type": kind[d.cell[rows]], "Language": np.where(v.lang == "en", "English", "Other"), "Prompt characters": chars.to_numpy(),
           "Topic": np.array([f"{t:02d}" for t in d.topic[rows]]), "Week": v.ts.dt.strftime("%G-W%V").to_numpy(),
           "Turns": np.where(v.turns > 1, "Several", "One"), "Difficulty tags": np.array([f"{x} of 7" for x in v.difficulty])}
    if pair:
        seen = np.unique(np.r_[d.a[d.train], d.b[d.train]])
        cold = ~np.isin(d.a[rows], seen) | ~np.isin(d.b[rows], seen)
        gap = np.abs(d.tables.t["h_bt"][d.day[rows], d.a[rows]] - d.tables.t["h_bt"][d.day[rows], d.b[rows]])
        out |= {"Model seen in training": np.where(cold, "One is new", "Both known"),
                "Strength gap": pd.cut(gap, [-1, 0.15, 0.4, 0.8, 9], labels=["Tiny", "Small", "Medium", "Large"]).astype(str)}
    return pd.DataFrame(out)


def slices(task):
    d, t = load(), table(task, "test")
    winner, ref, _, _ = pick(task)
    y, group = (t.y.to_numpy() if task == "cost" else d.y[t.row]), d.group[t.row]
    lab = slice_labels(d, t.row.to_numpy(), task == "preference")
    masks = [(dim, val, (lab[dim] == val).to_numpy()) for dim in lab for val in sorted(lab[dim].unique())]
    name, org = np.array(d.models), np.array([provider(m) for m in d.models])
    if task == "preference":
        a, b = d.a[t.row], d.b[t.row]
        masks += [("Model", m, (a == i) | (b == i)) for i, m in enumerate(name)]
        masks += [("Provider", o, (org[a] == o) | (org[b] == o)) for o in np.unique(org)]
    else:
        masks += [("Model", m, (t.model == i).to_numpy()) for i, m in enumerate(name)]
        masks += [("Provider", o, org[t.model] == o) for o in np.unique(org)]
    out, base = [], row_loss(task, t[ref].to_numpy(), y)
    for dim, val, k in masks:
        if k.sum() < E["min_slice"]:
            continue
        gain = mt.mean_interval((base - row_loss(task, t[winner].to_numpy(), y))[k], group[k], 200)
        for m in (ref, *[x for x in models_in(task) if x not in BASELINES[task]]):
            p = t[m].to_numpy()[k]
            s = mt.classification(p, y[k]) if task == "preference" else mt.regression(p, y[k])
            out.append({"slice": dim, "value": val, "rows": int(k.sum()), "model": NAMES[m], **s,
                        **({"winner_gain": gain} if m == winner else {})})
    return out


def clusters(task):
    """A small tree on the winner's losses. Each leaf is a plain rule for where it does worst."""
    d, t = load(), table(task, "test")
    winner, _, _, _ = pick(task)
    y, r = (t.y.to_numpy() if task == "cost" else d.y[t.row]), t.row.to_numpy()
    p = t[winner].to_numpy()
    x = pd.DataFrame({"prompt characters": d.v.chars.to_numpy()[r], "turns": d.v.turns.to_numpy()[r], "code probability": d.ctx.pt_code.to_numpy()[r],
                      "math probability": d.ctx.pt_math.to_numpy()[r], "creative probability": d.ctx.pt_creative.to_numpy()[r],
                      "English probability": d.ctx.pt_english.to_numpy()[r]})
    if task == "preference":
        h = d.tables.t
        x["strength gap"] = np.abs(h["h_bt"][d.day[r], d.a[r]] - h["h_bt"][d.day[r], d.b[r]])
        x["games of the newer model"] = np.expm1(np.minimum(h["h_games"][d.day[r], d.a[r]], h["h_games"][d.day[r], d.b[r]]))
    else:
        x["games played by the model"] = np.expm1(d.tables.t["h_games"][d.day[r], t.model])
        x["past average tokens of the model"] = np.expm1(d.tables.t["h_len"][d.day[r], t.model])
    per = row_loss(task, p, y)
    leaf = DecisionTreeRegressor(max_leaf_nodes=10, min_samples_leaf=max(len(x) // 50, 200), random_state=SEED).fit(x, per)
    tree, at = leaf.tree_, leaf.apply(x)
    rule = {0: {}}  # node -> {(column, side): tightest threshold on the path}
    for n in range(tree.node_count):
        if tree.children_left[n] >= 0:
            c, v = x.columns[tree.feature[n]], tree.threshold[n]
            rule[tree.children_left[n]], rule[tree.children_right[n]] = rule[n] | {(c, "≤"): v}, rule[n] | {(c, ">"): v}
    text = lambda r: " and ".join(f"{c} {side} " + (f"{v:.2f}" if v < 10 else f"{v:,.0f}") for (c, side), v in r.items())
    out = []
    for n in np.unique(at):
        k = at == n
        o = {"rule": text(rule[n]), "rows": int(k.sum()), "share_pct": 100 * k.mean(), "mean_loss": per[k].mean(), "loss_vs_average": per[k].mean() / per.mean()}
        if task == "preference":
            q = k & (y != 0.5)
            c = mt.confusion(p[q], y[q])
            o |= {"false_positives": c["fp"], "false_negatives": c["fn"], "accuracy": mt.rates(c)["accuracy"], "ties_pct": 100 * (y[k] == 0.5).mean()}
        else:
            o |= {"bias_log": (p - y)[k].mean(), "rmse_log": np.sqrt(per[k].mean())}
        out.append(o)
    return sorted(out, key=lambda o: -o["mean_loss"])


# ---- ablation ----
def ablation_run(job):
    """Validation loss per vote for one set of inputs, with LightGBM at its tuned settings and early stopping per fold."""
    task, label, groups, change = job
    d, best = load(), json.loads((ARTIFACTS / f"tuning/{task}_lightgbm.json").read_text())
    per, rows = [], []
    for fit, val in folds(d):
        if change == "no ties":
            fit = fit[d.y[fit] != 0.5]
        (x, y), (xv, yv) = inputs(d, task, fit), inputs(d, task, val)
        cols = group_columns(x.columns, groups)
        x, xv = x[cols], xv[cols]
        if change == "leaky":
            x, xv = pd.concat([x, d.leaky(fit)], axis=1), pd.concat([xv, d.leaky(val)], axis=1)
        m = Model("lightgbm", task, best["best_params"]).fit(x, y, xv, yv)
        p = m._raw(xv[m.columns]) if change == "no symmetry" else m.predict(xv)
        per.append(row_loss(task, p, yv))
        rows.append(val if task == "preference" else d.answers(val)[2])
    return task, label, np.concatenate(per), np.concatenate(rows)


def ablation():
    groups, jobs = list(F["groups"]), []
    title = lambda g: g.replace("_", " ")
    for task in ("preference", "cost"):
        jobs += [(task, f"+ {title(g)}", groups[:i + 1], None) for i, g in enumerate(groups)]
        jobs += [(task, f"without {title(g)}", [x for x in groups if x != g], None) for g in groups]
    jobs += [("preference", "training without ties", groups, "no ties"), ("preference", "without A/B symmetry", groups, "no symmetry"),
             ("preference", "+ answer length and format (leaky, not deployable)", groups, "leaky")]
    with ProcessPoolExecutor(4) as ex:
        done = {(t, name): (per, r) for t, name, per, r in ex.map(ablation_run, jobs)}
    out, d = {}, load()
    for task in ("preference", "cost"):
        names = [n for t, n in done if t == task]
        full, rows = done[task, f"+ {title(groups[-1])}"]
        res, before = [], None
        for n in names:
            per, _ = done[task, n]
            step = n.startswith("+ ") and "leaky" not in n
            against = before if step else full
            res.append({"step": n, "kind": "add" if step else "remove" if n.startswith("without ") and "symmetry" not in n else "other",
                        "loss": float(per.mean()) if task == "preference" else float(np.sqrt(per.mean())),
                        # Positive = this change helps, against the previous step (add) or the full model (everything else).
                        "gain": None if against is None else mt.mean_interval(against - per, d.group[rows])})
            before = per if step else before
        out[task] = res
    return out


# ---- importance ----
def importance(task):
    d, t = load(), table(task, "test")
    winner, _, tree, _ = pick(task)
    rng = np.random.default_rng(SEED)
    x, y = inputs(d, task, np.flatnonzero(d.test))
    r = np.sort(rng.choice(len(x), 2000, replace=False))
    m = joblib.load(CACHE / f"models/{task}_{tree}.joblib")
    s = m.contributions(x.iloc[r])
    gap = np.abs(s.sum(1).to_numpy() - m.predict(x.iloc[r])).max()
    if gap > 1e-3:
        raise ValueError(f"SHAP values do not add up to the prediction (off by {gap})")
    size = s.drop(columns="base").abs().mean().sort_values(ascending=False)
    keep = list(size.index[:25])
    save_cols = pd.concat([s[keep + ["base"]].assign(rest=s.drop(columns=keep + ["base"]).sum(axis=1)).add_prefix("shap "),
                           x.iloc[r][keep].add_prefix("value ")], axis=1).astype(np.float32)
    save_cols["row"] = t.row.to_numpy()[r]
    save_cols.reset_index(drop=True).to_parquet(ARTIFACTS / f"shap_{task}.parquet", compression="zstd")
    # Permutation: shuffle one feature group (or one feature) and see how much the test loss rises.
    k = np.sort(rng.choice(len(x), min(len(x), 15000), replace=False))
    x, y = x.iloc[k].reset_index(drop=True), y[k]
    out = {"tree_model": NAMES[tree], "winner": NAMES[winner], "shap": [{"feature": f, "mean_abs_shap": float(v)} for f, v in size.items()],
           "shap_groups": [{"group": g, "mean_abs_shap": float(size[group_columns(size.index, [g])].sum())} for g in F["groups"]], "permutation": [], "permutation_groups": []}
    for fam in dict.fromkeys([tree, "mlp"]):
        m = joblib.load(CACHE / f"models/{task}_{fam}.joblib")
        base = loss(task, m.predict(x), y)

        def rise(cols):
            ups = []
            for _ in range(3):
                z = x.copy()
                z[cols] = z[cols].to_numpy()[rng.permutation(len(z))]
                ups.append(loss(task, m.predict(z), y) - base)
            return float(np.mean(ups))
        out["permutation_groups"] += [{"model": NAMES[fam], "group": g, "loss_increase": rise(group_columns(x.columns, [g]))} for g in F["groups"]]
        out["permutation"] += [{"model": NAMES[fam], "feature": f, "loss_increase": rise([f])} for f in keep]
    return out


def export_predictions():
    """Test predictions with readable groups, for the live threshold slider and the residual plots. No prompt text."""
    d = load()
    t = table("preference", "test")
    pd.concat([pd.DataFrame({"y": d.y[t.row]}), slice_labels(d, t.row.to_numpy()).drop(columns=["Topic", "Difficulty tags"]).astype("category"),
               t[models_in("preference")].astype(np.float32).rename(columns=NAMES)], axis=1
              ).to_parquet(ARTIFACTS / "predictions_preference.parquet", compression="zstd")
    t = table("cost", "test")
    k = np.sort(np.random.default_rng(SEED).choice(len(t), 30000, replace=False))
    t = t.iloc[k].reset_index(drop=True)
    lab = slice_labels(d, t.row.to_numpy(), pair=False).drop(columns=["Topic", "Difficulty tags"])
    lab["Provider"] = [provider(d.models[i]) for i in t.model]
    pd.concat([t[["y"]].astype(np.float32), lab.astype("category"), t[models_in("cost")].astype(np.float32).rename(columns=NAMES)], axis=1
              ).to_parquet(ARTIFACTS / "predictions_cost.parquet", compression="zstd")


def job(a):
    kind, task = a
    if kind == "compare":
        save(f"comparison_{task}.json", compare(task))
    elif kind == "curves":
        d, t = load(), table("preference", "test")
        save("curves.json", {NAMES[m]: mt.curves(t[m].to_numpy(float), d.y[t.row]) for m in models_in("preference")})
    elif kind == "slices":
        save(f"slices_{task}.json", slices(task))
    elif kind == "clusters":
        save(f"clusters_{task}.json", clusters(task))
    elif kind == "importance":
        save(f"importance_{task}.json", importance(task))
    else:
        export_predictions()


def main():
    jobs = [(k, t) for k in ("compare", "importance", "slices", "clusters") for t in ("preference", "cost")] + [("curves", ""), ("export", "")]
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(job, jobs))
    save("ablation.json", ablation())


if __name__ == "__main__":
    main()
