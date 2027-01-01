"""Packs the stored results for the website: python -m src.site -> static/data/*.gz

Files are gzipped here because Streamlit sends static files uncompressed. Tables with thousands of rows become binary columns.
"""
import gzip
import json
import math
import re

import numpy as np
import pandas as pd
from scipy.special import expit

from . import serve
from .config import ARTIFACTS, CFG, RESULTS, ROOT
from .evaluation.report import beats_mix, routers, within_limit
from .features.build import provider
from .labels import label

OUT = ROOT / "static" / "data"
HIDDEN = ("main", "visible", "high")
NAN = 65535


def read(name, folder=ARTIFACTS):
    path = folder / name
    return pd.read_parquet(path) if path.suffix == ".parquet" else json.loads(path.read_text())


def tidy(x):
    """Five significant digits, and null for what JSON cannot hold."""
    if isinstance(x, dict):
        return {str(k): tidy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [tidy(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (float, np.floating)):
        return float(f"{x:.5g}") if math.isfinite(x) else None
    return int(x) if isinstance(x, np.integer) else x


def rows(df):
    return df.to_dict("records")


def pack(df):
    """(header, bytes): numbers as 16 bits between the column's own limits, groups as 8 bits. Numbers come first, so they stay aligned."""
    nums = [c for c in df if pd.api.types.is_numeric_dtype(df[c])]
    head, body = [], []
    for c in [*nums, *(c for c in df if c not in nums)]:
        if c in nums:
            v = df[c].to_numpy(float)
            lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
            head.append({"name": c, "min": lo, "max": hi})
            body.append(np.where(np.isnan(v), NAN, np.round((np.nan_to_num(v) - lo) / ((hi - lo) or 1) * (NAN - 1))).astype("<u2").tobytes())
        else:
            g = df[c].astype("category")
            head.append({"name": c, "levels": [str(x) for x in g.cat.categories]})
            body.append(g.cat.codes.to_numpy().astype("u1").tobytes())
    return {"rows": len(df), "columns": head}, b"".join(body)


def readme(title):
    """One section of the README as [lead, items], so the site and the README cannot drift apart."""
    part = re.search(rf"^## {title}\n(.*?)(?=^## |\Z)", (ROOT / "README.md").read_text(), re.S | re.M).group(1)
    text = lambda s: re.sub(r"\s+", " ", s).strip()
    return [text(m) for m in re.findall(r"^(?:- |\d+\. )(.*?)(?=^(?:- |\d+\. )|^\s*$|^\*\*|\Z)", part, re.S | re.M)]


def singles(audit):
    """Every single model against the best one, on arena votes and on real chat traffic."""
    price = serve.models().set_index("model").usd_out
    return [{"model": m, "provider": provider(m), "usd_out": price[m], "arena": r, "wildchat": audit["wildchat_models"][m]} for m, r in audit["arena_models"].items()]


def facts():
    """The numbers in the headlines. Each comes from a stored result."""
    audit, router, later, life = read("cross_fitted_main.json", RESULTS), read("router.json"), read("votes_2026.json")["checks"]["before the votes"], read("shelf_life_2026.json")
    opus, limit = audit["arena_models"]["claude-opus-4-20250514"], CFG["current_models"]["main_limit"]
    safe = max(within_limit(audit["arena"]), key=lambda p: p["saved_pct"][0])
    age = pd.DataFrame(life["rows"])[lambda d: d.limit == limit].groupby("age")[["loss_frozen", "loss_tuned"]].mean()
    quality = read("insights.json")
    more = quality["taste"]["length"]["bins"][-1]
    months = quality["price_of_quality"]["rows"]
    price = [r["usd_per_1k"] for r in months]
    each = {h: read(f"cross_fitted_{h}.json", RESULTS) for h in HIDDEN}
    return {"default_points": opus["loss"], "default_cheaper_pct": 100 * (1 - 1 / (1 - opus["saved_pct"][0] / 100)), "worst_points": max(m["loss"][0] for m in audit["arena_models"].values()),
            "safe": safe, "routers": len(routers(audit["arena"])), "beats_mix": {h: len(beats_mix(a["arena"])) for h, a in each.items()},
            "wildchat_safe": {h: len(within_limit(a["wildchat"])) for h, a in each.items()},
            "start": age.loss_frozen[0], "frozen_12": age.loss_frozen[12], "tuned_12": age.loss_tuned[12], "slope": later["slope"], "ratings_hold": later["ratings_carry_over"], "ratings_gain": later["gain"],
            "limit_main": next(x for x in later["limits"] if x["limit"] == limit), "price_first": price[0], "price_last": price[-1], "price_from": months[0]["date"], "price_to": months[-1]["date"], "price_drop_pct": 100 * (1 - price[-1] / price[0]),
            "longest_wins": more["score"], "longer_wins": quality["taste"]["length"]["all"], "top_tenth_tokens": 100 * quality["spend"]["curve"]["tokens"][10], "gate": router["gate"],
            "median_tokens": quality["spend"]["median"], "mean_tokens": quality["spend"]["mean"]}


def files():
    audits = {h: read(f"cross_fitted_{h}.json", RESULTS) for h in HIDDEN}
    later = {h: read(f"later_votes_{h}.json", RESULTS) for h in HIDDEN}
    extra, compare = read("insights.json"), {t: read(f"comparison_{t}.json") for t in ("preference", "cost")}
    features = read("diagnostics/features.json")
    names = {f["feature"]: label(f["feature"]) for f in features}
    now = read("current_models.parquet")
    explore = read("explore.parquet").join(read("umap.parquet")).rename(columns=names)
    chance = read("predictions_preference.parquet")
    for m in (c["name"] for c in compare["preference"]["models"]):
        chance[m] = expit(chance[m])
    chance["y"] = np.select([chance.y == 1, chance.y == 0], ["A won", "B won"], "Tie or both bad")
    json_files = {
        "core": {"info": read("run_info.json"), "facts": facts(), "labels": names | {"rest": label("rest")}, "compare": compare, "singles": singles(audits["main"]),
                 "v1": {k: later["main"][k] for k in ("gate", "log_loss", "log_loss_gain_embedding_vs_segment", "train_votes", "test_votes", "reference")},
                 "routellm": read("routellm.json", RESULTS), "live_router": read("serving_info.json")["router"],
                 "try": {"models": serve.models().model.tolist(), "limits": CFG["routing"]["limits"][1:], "main_limit": CFG["routing"]["main_limit"],
                         **{k: CFG["serving"][k] for k in ("max_prompt_chars", "max_turns", "hidden_ratio", "max_hidden_ratio")}}},
        "routing": {"router": read("router.json"), "audit": {h: {k: audits[h][k] for k in ("votes", "from", "hull", "arena", "wildchat")} | {"singles": singles(audits[h])} for h in HIDDEN},
                    "later": {h: later[h]["policies"] for h in HIDDEN}, "cheap": extra["cheap_enough"], "types": read("segment_quality.json", RESULTS)},
        "shelf": {"new": {k: read("shelf_life_2026.json")[k] for k in ("dates", "models", "rows")}, "old": read("shelf_life.json", RESULTS)},
        "today": {"models": rows(now.assign(provider=now.organization)), "excluded": read("current_excluded.json"), "votes": read("votes_2026.json"), "price": extra["price_of_quality"],
                  "main_limit": CFG["current_models"]["main_limit"]},
        "compare": {"curves": read("curves.json"), "ablation": read("ablation.json"), "learning": extra["learning_curve"], "confidence": extra["confidence"],
                    "tuning": {f"{t}_{f}": read(f"tuning/{t}_{f}.json") for t in compare for f in CFG["models"]["search"]}},
        "errors": {t: {"slices": read(f"slices_{t}.json"), "clusters": read(f"clusters_{t}.json")} for t in compare},
        "explain": {t: read(f"importance_{t}.json") for t in compare},
        "data": {"cleaning": read("diagnostics/cleaning.json"), "features": features, "splits": read("diagnostics/splits.json"), "drift": read("diagnostics/drift.json"),
                 "licenses": read("diagnostics/licenses.json"), "audit": read("votes_audit.json", RESULTS), "limits": CFG["diagnostics"], "mix": read("training_mix.json"),
                 "wildchat": rows(pd.read_csv(RESULTS / "wildchat_mix.csv")), "taste": extra["taste"], "spend": extra["spend"],
                 "method": readme("How it works"), "caveats": readme("Limits")},
        "explore": {"correlation": read("diagnostics/correlation.json"), "pca": read("diagnostics/pca.json")["explained_variance"], "topics": read("diagnostics/topics.json"),
                    "pairs": [names[c] for c in CFG["diagnostics"]["pair_plot"]], "meaning": [names["pc_00"], names["pc_01"]]}}
    tables = {"explore": explore, "errors_preference": chance, "errors_cost": read("predictions_cost.parquet"),
              **{f"explain_{t}": read(f"shap_{t}.parquet").drop(columns="row") for t in compare}}
    for name, df in tables.items():
        head, body = pack(df)
        json_files.setdefault(name.split("_")[0], {})[f"table_{name}"] = head
        yield f"{name}.bin.gz", body
    for name, x in json_files.items():
        yield f"{name}.json.gz", json.dumps(tidy(x), separators=(",", ":"), allow_nan=False).encode()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, body in files():
        (OUT / name).write_bytes(gzip.compress(body, 9, mtime=0))


if __name__ == "__main__":
    main()
