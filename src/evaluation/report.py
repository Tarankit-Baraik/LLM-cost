"""Turns results/*.json into docs/index.html. Every number on the page comes from a results file."""
import json
from datetime import datetime, timezone

from ..data import sources as data
from .audit import DECISION_DATE

SCENARIOS = ("main", "visible", "high")
ROUTERS = ("embedding", "segment", "cost-only", "length")
# model, text, dx, dy, anchor, shown on phones
LABELS = [("gemini-2.5-pro", "Gemini 2.5 Pro", 4, -12, "end", 1), ("claude-opus-4-20250514", "Claude Opus 4", 0, 22, "middle", 1),
          ("o3-2025-04-16", "o3", 0, 22, "middle", 1), ("deepseek-r1-0528", "DeepSeek R1", 0, 26, "middle", 0),
          ("gemini-2.5-flash", "Gemini 2.5 Flash", 0, 24, "middle", 1), ("gemma-3-27b-it", "Gemma 3 27B", -4, 22, "start", 1)]


def load(name):
    return json.loads((data.RESULTS / name).read_text())


def signed(x, d=2):
    return f"{x:+.{d}f}".replace("-", "−")


def span(c, d=2):
    return f"{signed(c[1], d)} to {signed(c[2], d)}"


def routers(rows):
    return [r for r in rows if r["limit"] and r["policy"] in ROUTERS]


def within_limit(rows, points=2):
    """Router settings that save money and whose whole 95% interval stays within the quality limit."""
    return [r for r in routers(rows) if r["loss"][2] <= points and r["saved_pct"][0] > 0]


def beats_mix(rows):
    return [r for r in routers(rows) if r["vs_random_mix"][1] > 0]


def build():
    cross = {s: load(f"cross_fitted_{s}.json") for s in SCENARIOS}
    later = {s: load(f"later_votes_{s}.json") for s in SCENARIOS}
    life, rl, prices = load("shelf_life.json"), load("routellm.json"), data.prices()
    main, models = cross["main"], cross["main"]["arena_models"]
    n = len(routers(main["arena"]))
    wins = {s: len(beats_mix(cross[s]["arena"])) for s in SCENARIOS}
    wild = {s: len(within_limit(cross[s]["wildchat"])) for s in SCENARIOS}
    safe = max(within_limit(main["arena"]), key=lambda r: r["saved_pct"][0])
    top_gain = max(r["vs_random_mix"][0] for s in SCENARIOS for mix in ("arena", "wildchat") for r in routers(cross[s][mix]))
    opus, best_usd = models["claude-opus-4-20250514"], main["arena"][0]["usd_per_1k"][0]
    gates = [later[s]["gate"] for s in SCENARIOS]
    g, ll = gates[0]["utility_gain_points"], later["main"]["log_loss_gain_embedding_vs_segment"]
    half = next(r for r in rl["settings"] if r["weak_share"] == 0.5)["vs_random_same_share"]
    frozen = [r for r in life["from_first_start"] if r["policy"] == "one model" and r["limit"] == 2]
    months = next(r["age"] for r in frozen if r["displaced_pct"])
    stale = max(v[2] for v in life["by_age"]["regret_pct_of_spend"].values())
    return {
        "scenarios": {s: {k: cross[s][k] for k in ("arena", "wildchat", "arena_models", "wildchat_models", "hull")} for s in SCENARIOS},
        "candidates": life["candidates"], "labels": LABELS, "retired": life["retired"],
        "shelf": [{"month": d, "sold": k} for d, k in zip(life["dates"], life["still_sold"])],
        "intro": f"We scored {life['candidates']} models and five kinds of router on {main['votes']:,} real human votes. Changing the default model "
                 f"moved quality by up to {max(m['loss'][0] for m in models.values()):.0f} points. Routing gained at most {top_gain:.0f} points over a random mix of the same cost, whatever we assumed about hidden costs.",
        "figures": [
            [f"{opus['loss'][0]:.0f} points", "Quality gained with Gemini 2.5 Pro instead of Claude Opus 4 as the default model, "
             f"at {100 * (1 - best_usd / opus['usd_per_1k'][0]):.0f}% lower cost"],
            [f"{safe['saved_pct'][0]:.0f}% saved", "The most any router saved on arena traffic while its quality loss stayed within 2 points, at 95% confidence. "
             + ("On WildChat traffic, none met that limit" if not wild["main"] else f"On WildChat traffic, {wild['main']} settings met that limit")],
            [f"{sum(x['passed'] for x in gates)} of {len(gates)}", "Cost assumptions under which the learned router beat a simple prompt-type table"]],
        "wins": f"The answer depends on hidden reasoning tokens, which providers bill but do not show. Of {n} router settings on arena traffic, "
                f"{wins['main']} clearly beats a random mix with our best estimate, {wins['visible']} do with no hidden tokens and {wins['high']} do at five times the visible tokens. "
                "Measure this ratio on your own bills first.",
        "life": f"We froze each policy on {DECISION_DATE} and in every later month, then replayed real prices and published retirement dates. "
                f"{len(life['repriced'])} of {life['candidates']} models changed price and {len(life['retired'])} retired. Keeping stale prices never cost "
                f"more than {stale:.1f}% of spend, even at the top of the 95% interval. The best single model lasted {months} months. When it retired, "
                f"expected quality fell {50 - frozen[-1]['q_frozen']:.0f} points on the next choice.",
        "tests": [
            ["Does a learned router beat a simple prompt-type table on later votes?", f"{signed(g[0])} points", span(g), "No. Rejected by the rule fixed in advance"],
            ["Does it predict votes better?", f"{ll[0]:.4f} lower log loss", f"{ll[1]:.4f} to {ll[2]:.4f}", "Yes, by a very small amount"],
            ["Does RouteLLM's released router beat a coin flip between the same two models?", f"{signed(half[0])} points", span(half),
             "Yes" if half[1] > 0 else "Not shown"],
            ["Does any router setting keep the 2-point limit on WildChat traffic?", f"{wild['main']} of {n} settings", "",
             f"{'Yes' if wild['main'] else 'No'}; {wild['visible']} with no hidden tokens, {wild['high']} at five times"],
            ["Do stale prices hurt a frozen policy?", f"At most {stale:.1f}% of spend", "", "No, within this set of models"]],
        "foot": "Sources: LMArena arena-human-preference-140k, AI2 WildChat-4.8M, LiteLLM price history. "
                f"Later-vote tests use {later['main']['test_votes']:,} votes from {later['main']['test_from']} on; charts use {main['votes']:,} cross-fitted votes. "
                "Win rate is the expected share of votes against Gemini 2.5 Pro, the best single model in training.",
        "stamp": f"Static page, not live. Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC. Data version: votes to {data.votes().ts.max():%Y-%m-%d}, "
                 f"prices to {prices.date.max()} (LiteLLM commit {prices.commit.iloc[-1]}). Model version: ridge vote model on multilingual-e5-small int8 embeddings.",
    }


def page():
    html = (data.ROOT / "docs/template.html").read_text()
    blob = json.dumps(build(), separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    (data.ROOT / "docs/index.html").write_text(html.replace("/*DATA*/null", blob))


if __name__ == "__main__":
    page()
