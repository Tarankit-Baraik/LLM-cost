"""Data-quality tables for the dashboard: cleaning, missing values, outliers, splits, drift, and a sample to explore."""
import json

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.manifold import TSNE

from ..config import ARTIFACTS, CFG, RAW, RESULTS, SEED
from ..features.build import CELLS, load, prompt_shape, provider, topic_words
from ..features.prompt import embed
from ..models.train import folds, save
from . import sources

D = CFG["diagnostics"]
NUMERIC = {"turns": "conv_metadata.turns", "answer_tokens_a": "conv_metadata.sum_assistant_a_tokens",
           "answer_tokens_b": "conv_metadata.sum_assistant_b_tokens", "context_tokens_a": "conv_metadata.context_a_tokens",
           "context_tokens_b": "conv_metadata.context_b_tokens",
           "prompt_characters": "length(list_last(list_filter(conversation_a, lambda m: m.role = 'user')).content[1].text)"}


def describe(x):
    """Summary with Tukey outlier limits."""
    x = pd.Series(np.asarray(x, float))
    q = x.quantile([0.01, 0.25, 0.5, 0.75, 0.99])
    iqr = q[0.75] - q[0.25]
    lo, hi = q[0.25] - D["outlier_iqr"] * iqr, q[0.75] + D["outlier_iqr"] * iqr
    return {"rows": len(x), "missing_pct": 100 * x.isna().mean(), "mean": x.mean(), "std": x.std(), "min": x.min(), "p1": q[0.01], "p25": q[0.25],
            "median": q[0.5], "p75": q[0.75], "p99": q[0.99], "max": x.max(), "skew": x.skew(), "low_limit": lo, "high_limit": hi,
            "outlier_pct": 100 * ((x < lo) | (x > hi)).mean()}


def psi(old, new):
    """Population stability index over ten equal-count bins of `old`. Above 0.25 is usually called a large shift."""
    old, new = old[~np.isnan(old)], new[~np.isnan(new)]
    edges = np.unique(np.quantile(old, np.linspace(0, 1, D["drift_bins"] + 1)))[1:-1]
    share = lambda x: np.maximum(np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1) / len(x), 1e-4)
    p, q = share(old), share(new)
    return float(((q - p) * np.log(q / p)).sum())


def drift(old, new, name):
    out = []
    for c in old:
        a, b = old[c].to_numpy(float), new[c].to_numpy(float)
        s = psi(a, b)
        out.append({"comparison": name, "feature": c, "psi": s, "ks": ks_2samp(a[~np.isnan(a)], b[~np.isnan(b)]).statistic,
                    "mean_before": np.nanmean(a), "mean_after": np.nanmean(b),
                    "level": "large" if s > D["psi_alert"] else "moderate" if s > D["psi_warn"] else "small"})
    return out


def cleaning(d):
    raw = duckdb.execute(f"select {', '.join(f'{x} as {n}' for n, x in NUMERIC.items())} from read_parquet(?)",
                         [[str(p) for p in sorted((RAW / "arena").glob("*.parquet"))]]).df()
    v = d.v.rename(columns={"out_a": "answer_tokens_a", "out_b": "answer_tokens_b", "in_a": "context_tokens_a",
                            "in_b": "context_tokens_b", "chars": "prompt_characters"})
    log = json.loads((RESULTS / "votes_audit.json").read_text())
    empty = int((d.v.out_a == 0).sum() + (d.v.out_b == 0).sum())
    dropped = int((~d.test & ~d.train).sum())
    return {"steps": [{"step": "Votes downloaded", "rows": log["loaded"]}]
            + [{"step": "Removed: " + k.removeprefix("excluded_").replace("_", " "), "rows": -n} for k, n in log.items() if k.startswith("excluded_")]
            + [{"step": "Votes kept", "rows": log["kept"]}, {"step": "Removed from training: shares a session or prompt with the test period", "rows": -dropped},
               {"step": "Training and validation votes", "rows": int(d.train.sum())}, {"step": "Test votes", "rows": int(d.test.sum())},
               {"step": "Empty answers left out of the cost task", "rows": -empty}],
            "columns": [{"column": c, "stage": s, **describe(x[c])} for c in NUMERIC for s, x in (("raw", raw), ("cleaned", v))]}


def splits(d):
    parts = {"training": np.flatnonzero(d.train), "test": np.flatnonzero(d.test)}
    for i, (fit, val) in enumerate(folds(d), 1):
        parts |= {f"fold {i} fit": fit, f"fold {i} validation": val}
    kind = np.array([c.split("/")[0] for c in CELLS])[d.cell]
    seen = np.unique(np.r_[d.a[d.train], d.b[d.train]])
    out = []
    for name, r in parts.items():
        v = d.v.iloc[r]
        out.append({"split": name, "votes": len(r), "from": str(v.ts.min().date()), "to": str(v.ts.max().date()), "sessions": v.session.nunique(),
                    "models": len(set(v.model_a) | set(v.model_b)), "ties_pct": 100 * (v.y == 0.5).mean(), "a_wins_pct": 100 * (v.y == 1).mean(),
                    "english_pct": 100 * (v.lang == "en").mean(), **{f"{t}_pct": 100 * (kind[r] == t).mean() for t in np.unique(kind)},
                    "median_answer_tokens": np.median(np.r_[v.out_a, v.out_b]),
                    "votes_with_model_unseen_in_training_pct": 100 * (~(np.isin(d.a[r], seen) & np.isin(d.b[r], seen))).mean()})
    return out


def wildchat_features(d):
    """The same prompt features on a random sample of real chat traffic."""
    n, parts = D["wildchat_sample"], ", ".join(f"'{p}'" for p in sources.wildchat())
    df = duckdb.execute(f"""select * from (select ts, turns, prompt from read_parquet([{parts}]) where length(trim(prompt)) > 0)
                            using sample reservoir({n} rows) repeatable ({SEED})""").df()
    emb = embed(df.prompt, "wildchat_sample")
    cols, _, _ = d.enc.transform(df.prompt, emb)
    return pd.concat([prompt_shape(df.prompt, df.prompt.str.len(), df.turns, df.ts), cols], axis=1)


def main():
    d = load()
    x = d.pair(np.arange(len(d.v)))
    x = x.loc[:, ~x.columns.str.startswith(("id_", "org_"))]
    last_fit, last_val = list(folds(d))[-1]
    save("diagnostics/cleaning.json", cleaning(d))
    save("diagnostics/splits.json", splits(d))
    part = {"training": x[d.train], "test": x[d.test]}
    save("diagnostics/features.json", [{"feature": c, "split": s, **describe(f[c])} for s, f in part.items() for c in x])
    wild = wildchat_features(d)
    arena = d.ctx.copy()
    arena["ps_log_chars"] = np.log1p(np.minimum(d.v.chars, CFG["data"]["prompt_chars"]))  # WildChat prompts are cut at this length
    save("diagnostics/drift.json", drift(x.iloc[last_fit], x.iloc[last_val], "training to validation") + drift(x[d.train], x[d.test], "training to test")
         + drift(arena, wild[arena.columns], "arena to WildChat"))

    r = np.sort(np.random.default_rng(SEED).choice(len(x), D["explore_sample"], replace=False))
    v = d.v.iloc[r].reset_index(drop=True)
    s = x.iloc[r].reset_index(drop=True).astype(np.float32)
    for i, (name, col) in enumerate({"Prompt characters": v.chars, "Turns": v.turns, "Answer length, A (tokens)": v.out_a / v.turns,
                                     "Answer length, B (tokens)": v.out_b / v.turns}.items()):
        s.insert(i, name, col.astype(np.float32))
    label = pd.DataFrame({
        "Prompt type": np.array([c.split("/")[0] for c in CELLS])[d.cell[r]], "Language": np.where(v.lang == "en", "English", "Other"),
        "Topic": [f"{t:02d}" for t in d.topic[r]], "Result": v.winner.map({"model_a": "A wins", "model_b": "B wins", "tie": "Tie", "both_bad": "Both bad"}),
        "Split": np.where(d.test[r], "Test", "Training"), "Provider A": [provider(m) for m in v.model_a], "Month": v.ts.dt.strftime("%Y-%m")})
    pcs = [c for c in s if c.startswith("pc_")]
    tsne = np.full((len(s), 2), np.nan, np.float32)
    n = D["tsne_sample"]
    tsne[:n] = TSNE(2, random_state=SEED, init="pca", perplexity=30).fit_transform(s[pcs].to_numpy()[:n])
    s["t-SNE 1"], s["t-SNE 2"] = tsne.T
    pd.concat([label, s.drop(columns=pcs[8:])], axis=1).to_parquet(ARTIFACTS / "explore.parquet", compression="zstd")
    corr = x[d.train].loc[:, ~x.columns.str.startswith("pc_")].corr(method="spearman")
    save("diagnostics/correlation.json", {"features": list(corr), "values": corr.round(3).to_numpy().tolist()})
    words = topic_words(d.v.prompt[d.train], d.topic[d.train])
    save("diagnostics/topics.json", [{"topic": f"{t:02d}", "typical_words": w, "votes": int((d.topic == t).sum()),
                                      "english_pct": 100 * float((d.v.lang[d.topic == t] == "en").mean())} for t, w in enumerate(words)])
    save("diagnostics/pca.json", {"explained_variance": d.enc.explained[:CFG["embedding"]["directions"]].tolist()})
    save("diagnostics/licenses.json", sources.check_licenses())


if __name__ == "__main__":
    main()
