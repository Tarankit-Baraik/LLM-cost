"""Downloads the real datasets and turns them into small local tables."""
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import yaml
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..config import CACHE, CATALOG, CFG, PRICES, RAW, RESULTS, ROOT

D = CFG["data"]
HF, ARENA, WILDCHAT, LITELLM, PRICE_FILE = (D[k] for k in ("hf_url", "arena", "wildchat", "litellm", "price_file"))
EXPECTED_VOTES, EXPECTED_CHATS, PROMPT_CHARS = D["expected_votes"], D["expected_chats"], D["prompt_chars"]


def catalog():
    return pd.read_csv(CATALOG).set_index("model")


def download(url, path):
    """Atomic: an interrupted download never leaves a file that looks complete."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{uuid4().hex}.part")  # its own name, so two processes cannot mix their files
        try:
            subprocess.run(["curl", "-sSfL", "--retry", "10", "--retry-max-time", "1800", "-o", tmp, url], check=True)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return path


def groups(session, prompt):
    """Votes sharing a session or an identical prompt get one group, so they stay on one side of a split."""
    s = pd.factorize(np.asarray(session))[0]
    p = pd.factorize(pd.Series(prompt).str.lower().str.split().str.join(" "))[0]
    n = len(s)
    rows = np.r_[np.arange(n), np.arange(n)]
    cols = np.r_[n + s, n + s.max() + 1 + p]
    size = n + s.max() + p.max() + 2
    return connected_components(coo_matrix((np.ones(2 * n), (rows, cols)), (size, size)), directed=False)[1][:n]


def segment(is_code, math, creative):
    return np.select([is_code, math, creative], ["code", "math", "creative"], "other")


def votes():
    """One row per human vote. Model outputs are never kept: their licence depends on each provider."""
    import duckdb  # here, so that serving does not load it

    out = CACHE / "votes.parquet"
    if out.exists():
        return pd.read_parquet(out)
    files = [f"data/train-{i:05d}-of-00007.parquet" for i in range(7)]
    with ThreadPoolExecutor(7) as ex:
        paths = list(ex.map(lambda f: str(download(HF.format(ARENA, f), RAW / "arena" / Path(f).name)), files))
    df = duckdb.execute(
        """select id, evaluation_session_id as session, "timestamp" as ts, model_a, model_b, winner, language,
             is_code, category_tag."math_v0.1".math as math, category_tag."creative_writing_v0.1".creative_writing as creative,
             conv_metadata.turns as turns,
             conv_metadata.context_a_tokens as in_a, conv_metadata.context_b_tokens as in_b,
             conv_metadata.sum_assistant_a_tokens as out_a, conv_metadata.sum_assistant_b_tokens as out_b,
             left(list_last(list_filter(conversation_a, lambda m: m.role = 'user')).content[1].text, ?) as prompt
           from read_parquet(?)""", [PROMPT_CHARS, paths]).df()
    if len(df) != EXPECTED_VOTES:
        raise ValueError(f"expected {EXPECTED_VOTES} votes, got {len(df)}: the dataset changed")
    log = {"loaded": len(df)}
    checks = {
        "duplicate_id": df.id.duplicated(),
        "same_model_twice": df.model_a == df.model_b,
        "empty_prompt": df.prompt.fillna("").str.strip() == "",
        "missing_tokens": df[["in_a", "in_b", "out_a", "out_b"]].isna().any(axis=1),
        "unknown_winner": ~df.winner.isin(["model_a", "model_b", "tie", "both_bad"]),
    }
    drop = pd.Series(False, df.index)
    for name, bad in checks.items():
        log[f"excluded_{name}"] = int((bad & ~drop).sum())
        drop |= bad
    df = df[~drop].sort_values("ts", kind="stable").reset_index(drop=True)
    log["kept"] = len(df)
    # A tie and "both bad" both say the vote does not favour either model.
    df["y"] = df.winner.map({"model_a": 1.0, "model_b": 0.0, "tie": 0.5, "both_bad": 0.5})
    # The published tags are labels only: is_code also reflects the answers, which a router cannot see.
    df["tag"] = segment(df.is_code.eq(True), df.math.eq(True), df.creative.eq(True))
    df["lang"] = np.where(df.language == "en", "en", "other")
    df["group"] = groups(df.session, df.prompt)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "votes_audit.json").write_text(json.dumps(log, indent=1))
    return df


def extras():
    """Extra columns for v2, in the order of votes(). Names starting with lk_ describe the answers: never a model input."""
    import duckdb  # here, so that serving does not load it

    out = CACHE / "extras.parquet"
    if not out.exists():
        v = votes()

        def marks(s):
            m = "conv_metadata."
            heads = " + ".join(f"{m}header_count_{s}.h{i}" for i in range(1, 7))
            return f"""{heads} + {m}list_count_{s}.ordered + {m}list_count_{s}.unordered
                       + {m}bold_count_{s}."**" + {m}bold_count_{s}."__" """
        crit = " + ".join(f'category_tag."criteria_v0.1".{c}::int' for c in (
            "complexity", "creativity", "domain_knowledge", "problem_solving", "real_world", "specificity", "technical_accuracy"))
        df = duckdb.execute(
            f"""select id, length(list_last(list_filter(conversation_a, lambda m: m.role = 'user')).content[1].text) as chars,
                  {crit} as difficulty, ({marks("a")})::int as lk_fmt_a, ({marks("b")})::int as lk_fmt_b
                from read_parquet(?)""", [[str(p) for p in sorted((RAW / "arena").glob("*.parquet"))]]).df()
        df.set_index("id").loc[v.id].reset_index(drop=True).to_parquet(out)
    return pd.read_parquet(out)


def check_licenses():
    """Compares each dataset card's license with the one in config.yaml. Raises if a publisher changed it."""
    found = {}
    for name, want in D["licenses"].items():
        card = subprocess.run(["curl", "-sSfL", "--retry", "5", D["hf_url"].format(name, "README.md")],
                              check=True, capture_output=True, text=True).stdout
        head = yaml.safe_load(card.split("---")[1])
        found[name] = str(head.get("license")).lower()
        if found[name] != want:
            raise ValueError(f"{name}: license is {found[name]}, config.yaml says {want}")
    return found


def _wildchat_part(i):
    import duckdb  # here, so that serving does not load it

    out = CACHE / f"wildchat/{i:02d}.parquet"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        raw = download(HF.format(WILDCHAT, f"data/train-{i:05d}-of-00086.parquet"), RAW / f"wildchat/{i:02d}.parquet")
        tmp = out.with_suffix(".part")
        with duckdb.connect(config={"threads": 1}) as con:
            con.execute(
                f"""copy (select conversation_hash as id, "timestamp" as ts, model, language, turn as turns,
                      left(conversation[1].content, {PROMPT_CHARS}) as prompt
                    from read_parquet('{raw}')) to '{tmp}' (format parquet, compression zstd)""")
        tmp.rename(out)
        raw.unlink()  # 15 GB raw does not need to stay on disk
    return out


def wildchat():
    """Every WildChat conversation, reduced to its first user prompt."""
    import duckdb  # here, so that serving does not load it

    with ThreadPoolExecutor(3) as ex:
        paths = [str(p) for p in ex.map(_wildchat_part, range(86))]
    n = duckdb.execute("select count(*) from read_parquet(?)", [paths]).fetchone()[0]
    if n != EXPECTED_CHATS:
        raise ValueError(f"expected {EXPECTED_CHATS} conversations, got {n}")
    return paths


def price_commits(dates, since):
    """Last LiteLLM commit before each date. `since` must lie well before the first date. Needs git."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["git", "clone", "-q", "--bare", "--single-branch", "--filter=tree:0",
                        f"--shallow-since={since}", f"https://github.com/{LITELLM}", tmp], check=True)
        return {d: subprocess.run(["git", "-C", tmp, "log", "-1", f"--before={d} 00:00:00Z", "--format=%H"],
                                  check=True, capture_output=True, text=True).stdout.strip() for d in dates}


def build_prices(end="2026-12-28"):
    """Month-start prices of the 2025 models, for the routing audit. Writes data/prices.csv."""
    keys = sorted(set(catalog().price_key))
    dates = [d.strftime("%Y-%m-%d") for d in pd.date_range("2025-05-01", end, freq="MS")] + [end]
    sha = price_commits(dates, "2025-04-01")

    def snapshot(d):
        url = f"https://raw.githubusercontent.com/{LITELLM}/{sha[d]}/{PRICE_FILE}"
        return d, json.loads(download(url, RAW / f"prices/{d}.json").read_text())

    with ThreadPoolExecutor(6) as ex:
        snaps = dict(ex.map(snapshot, dates))
    rows = []
    for d, snap in snaps.items():
        for k in keys:
            e = snap.get(k)
            if e and e.get("input_cost_per_token") and e.get("output_cost_per_token"):
                rows.append((d, k, e["input_cost_per_token"] * 1e6, e["output_cost_per_token"] * 1e6,
                             e.get("deprecation_date"), sha[d][:12]))
    df = pd.DataFrame(rows, columns=["date", "price_key", "usd_in", "usd_out", "deprecation_date", "commit"])
    df.round(6).to_csv(PRICES, index=False)
    return df


def prices():
    return pd.read_csv(PRICES)


def snapshots():
    """date -> LiteLLM commit, for the prices of models on sale now. src/refresh.py adds a month at a time."""
    return pd.read_csv(ROOT / CFG["paths"]["snapshots"]).set_index("date").commit


def retirement(p):
    """Date each price key stops being usable, or NaT.

    The published deprecation date wins. LiteLLM also deletes old rows in bulk, so a
    missing row only counts as retirement when no date was ever published.
    """
    dep = p.dropna(subset=["deprecation_date"])
    dep = dep[dep.deprecation_date.str.match(r"^\d{4}-\d\d-\d\d$")].groupby("price_key").deprecation_date.last()
    last = p.groupby("price_key").date.max()
    gone = last[last < p.date.max()]
    return pd.to_datetime(gone.to_frame("d").d.reindex(last.index)).where(
        ~last.index.isin(dep.index), pd.to_datetime(dep).reindex(last.index))
