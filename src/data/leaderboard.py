"""LMArena's published ratings joined with LiteLLM prices. Exact name matches only; every other model is listed as excluded."""
import json
import re
from collections import defaultdict

import pandas as pd

from ..config import CFG, RAW
from .sources import HF, LITELLM, PRICE_FILE, download, prices

C = CFG["current_models"]
EFFORT = r"-(max|x-?high|high|medium|low|minimal|none|thinking|reasoning|non-reasoning|non-thinking|no-thinking)(-\d+k)?$"
DATE = r"-(20\d{6}|20\d\d-\d\d-\d\d)$"


def norm(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def spellings(name):
    """The name as published, then without notes in brackets, dates and reasoning-effort suffixes."""
    n = norm(re.sub(r"\(.*?\)", "", name))
    out = [n]
    for _ in range(3):
        n = re.sub(DATE, "", re.sub(EFFORT, "", n))
        out.append(n)
    return list(dict.fromkeys(out))


def is_reasoning(name):
    return bool(re.search(r"\b(max|x-?high|high|medium|thinking|reasoning)\b", name.lower())) and not re.search(r"non-(thinking|reasoning)|no-thinking", name.lower())


def price_index(date):
    """normalised model name -> [(LiteLLM key, USD per 1M input, USD per 1M output)] in one monthly snapshot."""
    p = prices()
    commit = p.commit[p.date == date].iloc[0]
    url = f"https://raw.githubusercontent.com/{LITELLM}/{commit}/{PRICE_FILE}"
    snap, out = json.loads(download(url, RAW / f"prices/{date}.json").read_text()), defaultdict(list)
    for k, e in snap.items():
        if isinstance(e, dict) and e.get("mode") in ("chat", "responses") and e.get("input_cost_per_token") and e.get("output_cost_per_token"):
            usd = float(e["input_cost_per_token"]) * 1e6, float(e["output_cost_per_token"]) * 1e6
            if max(usd) <= C["max_usd"]:
                out[norm(k.split("/")[-1])].append((k, *usd))
    return out


def price(index, name, org):
    """(matched name, LiteLLM source, USD in, USD out). The maker's own price if listed, else the median over hosts."""
    for s in spellings(name):
        hosts = index.get(s)
        if hosts:
            own = [h for h in hosts if h[0].rpartition("/")[0] == C["makers"].get(org, "-")]
            if own:
                return s, own[0][0], own[0][1], own[0][2]
            mid = pd.DataFrame(hosts).iloc[:, 1:].median()
            return s, f"median of {len(hosts)} hosts", mid.iloc[0], mid.iloc[1]
    return None


def ratings(which="latest"):
    path = download(HF.format(CFG["data"]["leaderboard"], f"text/{which}-00000-of-00001.parquet"), RAW / f"leaderboard/{which}.parquet")
    t = pd.read_parquet(path, columns=["model_name", "organization", "license", "rating", "rating_lower", "rating_upper", "vote_count",
                                       "category", "leaderboard_publish_date"])
    # LMArena sometimes lists one model twice; keep the row with more votes.
    return t.sort_values("vote_count", ascending=False).drop_duplicates(["model_name", "category", "leaderboard_publish_date"])
