"""Does this project's advice fit your own traffic? python -m src.own_traffic your_log.csv [--max-loss 5] [--out report.json]

Reads a CSV, JSONL or Parquet log with one row per answer. It runs on your machine, sends nothing anywhere, and writes totals only.

Required columns:  prompt, model, output_tokens (the tokens a user sees)
Optional columns:  billed_output_tokens (from your bill, hidden reasoning tokens included), input_tokens, turns
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from . import serve, traffic
from .config import CFG, SEED
from .data import leaderboard as lb
from .evaluation.votes_2026 import matcher

O, S = CFG["own_traffic"], CFG["serving"]


def read(path):
    kind = Path(path).suffix.lower()
    t = pd.read_parquet(path) if kind == ".parquet" else pd.read_json(path, lines=True) if kind == ".jsonl" else pd.read_csv(path)
    missing = {"prompt", "model", "output_tokens"} - set(t)
    if missing:
        raise ValueError(f"The log lacks these columns: {', '.join(sorted(missing))}")
    t["prompt"] = t.prompt.fillna("").astype(str).str.strip()
    ok = (t.prompt != "") & (t.prompt.str.len() <= S["max_prompt_chars"]) & (pd.to_numeric(t.output_tokens, errors="coerce") > 0) & t.model.notna()
    if ok.sum() < O["min_rows"]:
        raise ValueError(f"Only {ok.sum()} usable rows. At least {O['min_rows']} are needed.")
    return t[ok].reset_index(drop=True), int((~ok).sum())


def hidden(t):
    """Billed over visible output tokens per model: the number the 2026 recommendations need and nobody publishes."""
    if "billed_output_tokens" not in t:
        return None
    b = t[t.billed_output_tokens.notna()]
    low = b.billed_output_tokens < b.output_tokens
    if low.any():
        raise ValueError(f"{low.sum()} rows bill fewer output tokens than the user sees. Check which column is which.")
    g = b.groupby("model")[["billed_output_tokens", "output_tokens"]].sum()
    g = g.billed_output_tokens / g.output_tokens
    unseen = (g == 1) & g.index.map(lambda m: lb.is_reasoning(str(m)))  # such a model does think, so the column lacks its hidden tokens
    return {"by_model": g[~unseen].round(2).to_dict(), "not_in_your_bill_column": list(g.index[unseen]), "assumed_here": S["hidden_ratio"]}


def check(t, max_loss):
    now = serve.current().sort_values("overall", ascending=False)
    find, usd = matcher(now.model), now.set_index("model")[["usd_in", "usd_out", "reasoning"]]
    ratio = hidden(t)
    measured = {find(str(m)): r for m, r in ratio["by_model"].items()} if ratio else {}
    s = t.sample(min(len(t), O["sample"]), random_state=SEED)
    facts, rows = [], []
    for r in s.itertuples():
        given = {k: int(getattr(r, k)) for k in ("turns", "input_tokens") if pd.notna(getattr(r, k, None))}
        a = serve.recommend(r.prompt, max_loss, "2026", **given)
        facts.append(traffic.describe(a["prompt_type"], a["english"], len(r.prompt)))
        mine, options = find(str(r.model)), {c["model"]: c for c in a["candidates"]}
        if mine not in options:
            continue

        def cost(m):  # the same visible answer length for both; hidden tokens from the bill where the log has them, else assumed
            return (a["input_tokens"] * usd.usd_in[m] + r.output_tokens * measured.get(m, S["hidden_ratio"] if usd.reasoning[m] else 1) * usd.usd_out[m]) / 1000
        q = {m: options[m]["quality_points_against_best"] for m in (mine, a["model"])}
        rows.append({"model": r.model, "tokens": r.output_tokens, "assumed": options[mine]["expected_tokens"], "usd": cost(mine), "usd_advised": cost(a["model"]),
                     "points": q[a["model"]] - q[mine], "advised": a["model"]})
    out = {"rows": len(t), "sampled": len(s), "drift": traffic.drift(facts), "hidden_tokens": ratio}
    if not rows:
        return out | {"advice": "None of your models has both a rating and a price here."}
    x = pd.DataFrame(rows)
    return out | {
        "matched": len(x), "unmatched_models": sorted(set(s.model.astype(str)) - set(x.model.astype(str))),
        "answer_length": {m: {"yours": float(g.tokens.mean()), "assumed": float(g.assumed.mean())} for m, g in x.groupby("model")},
        "advice": {"max_loss": max_loss, "usd_per_1k_now": float(x.usd.mean()), "usd_per_1k_advised": float(x.usd_advised.mean()),
                   "saving_pct": float(100 * (1 - x.usd_advised.sum() / x.usd.sum())), "quality_points_against_yours": float(x.points.mean()),
                   "models_advised": {m: float(n) for m, n in x.advised.value_counts(normalize=True).round(3).items()}},
        "warning": "Quality points come from published ratings. On real votes from July 2026 the gaps were "
                   f"{serve.votes_2026()['slope'][0]:.1f} times as large. Try the advice on part of your traffic before you switch."}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("log")
    p.add_argument("--max-loss", type=float, default=CFG["current_models"]["main_limit"], help="quality you accept to lose, in points")
    p.add_argument("--out", help="also write the report to this JSON file")
    a = p.parse_args()
    t, dropped = read(a.log)
    text = json.dumps({"dropped_rows": dropped} | check(t, a.max_loss), indent=1, default=float)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
