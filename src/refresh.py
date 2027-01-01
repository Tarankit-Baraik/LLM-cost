"""New ratings and prices for the models on sale now: python -m src.refresh

Runs monthly on GitHub. It needs no votes and touches no trained model: only the ratings table, the shelf-life
replay, the price of quality, the report and the website data change.
"""
import json
from datetime import datetime, timezone

import pandas as pd

from . import site
from .config import ARTIFACTS, CFG, RAW, ROOT
from .data import sources
from .evaluation import current, insights, summary
from .models.train import save


def add_months(known, today):
    """date -> commit with every month start up to `today`. A date inside a month goes once a newer month start replaces it."""
    want = [d for d in pd.date_range(known.index.min(), today, freq="MS").strftime("%Y-%m-%d") if d not in known.index]
    if not want:
        return known
    found = sources.price_commits(want, since=str((pd.Timestamp(want[0]) - pd.Timedelta(days=30)).date()))
    if not all(found.values()):
        raise ValueError(f"No LiteLLM commit found for {[d for d, c in found.items() if not c]}")
    known = known[known.index.str.endswith("-01")]
    return pd.concat([known, pd.Series({d: c[:12] for d, c in found.items()}, name="commit")]).sort_index().rename_axis("date")


def main():
    path = ROOT / CFG["paths"]["snapshots"]
    old = pd.read_parquet(ARTIFACTS / "current_models.parquet")
    use = pd.DataFrame(json.loads((ARTIFACTS / "shelf_life_2026.json").read_text())["usage"]).set_index("type")
    add_months(sources.snapshots(), datetime.now(timezone.utc).date()).to_csv(path)
    for f in (RAW / "leaderboard").glob("*.parquet"):
        f.unlink()  # a cached copy would hide the new ratings
    current.today()
    new = pd.read_parquet(ARTIFACTS / "current_models.parquet")
    if len(new) < CFG["current_models"]["min_kept_share"] * len(old):
        raise ValueError(f"Only {len(new)} models have a price, {len(old)} had one before. A source changed its format or names.")
    current.shelf_life(use)
    save("insights.json", json.loads((ARTIFACTS / "insights.json").read_text()) | {"price_of_quality": insights.price_of_quality(use)})
    info = json.loads((ARTIFACTS / "run_info.json").read_text())
    (ARTIFACTS / "run_info.json").write_text(json.dumps(info | {"refreshed": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}, indent=1) + "\n")
    summary.main()
    site.main()
    both = old.merge(new, on="model", suffixes=("_old", ""))
    moved = both[(both.usd_out != both.usd_out_old) | (both.usd_in != both.usd_in_old)]
    print(f"Ratings of {new.ratings_date[0]}, prices of {new.price_date[0]}: {len(new)} models, {len(new) - len(both)} new, {len(old) - len(both)} gone, {len(moved)} changed price.")
    print("\n".join(f"- {m.model}: ${m.usd_in_old:g} / ${m.usd_out_old:g} to ${m.usd_in:g} / ${m.usd_out:g} per 1M tokens in / out" for m in moved.itertuples()))


if __name__ == "__main__":
    main()
