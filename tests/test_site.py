"""The website's data, its headline numbers and the function behind Try it."""
import gzip
import re

import numpy as np
import pandas as pd
import pytest

from src import site
from src.config import ROOT
from src.evaluation import insights


def test_site_data_matches_the_stored_results():
    built = dict(site.files())
    stored = {p.name: gzip.decompress(p.read_bytes()) for p in site.OUT.glob("*.gz")}
    assert built.keys() == stored.keys()
    stale = [n for n, body in built.items() if stored[n] != body]
    assert not stale, f"run python -m src.site: {stale}"


def test_readme_says_what_the_results_say():
    # Without the numbers on models sold now: the monthly refresh changes those, and the README gives their dates.
    f, text = site.facts(), re.sub(r"\s+", " ", (ROOT / "README.md").read_text())
    for said in (f"by {f['default_points'][0]:.0f} points [{f['default_points'][1]:.1f}, {f['default_points'][2]:.1f}] at {f['default_cheaper_pct']:.0f}% lower cost",
                 f"up to {f['worst_points']:.0f} points", f"saves {f['safe']['saved_pct'][0]:.0f}%", f"none of the {f['routers']} settings",
                 f"{f['longer_wins'][0]:.1f}% of the time", f"{f['longest_wins'][0]:.1f}% [", f"holds {f['top_tenth_tokens']:.0f}% of all output tokens"):
        assert said in text, said


def test_packed_tables_keep_their_values():
    df = pd.DataFrame({"x": [0.0, 0.25, np.nan, 10.0], "flat": [3.0] * 4, "kind": ["b", "a", "b", "a"]})
    head, body = site.pack(df)
    x = np.frombuffer(body, "<u2", 4)
    col = head["columns"][0]
    assert x[2] == site.NAN and np.allclose(col["min"] + x[[0, 1, 3]] * (col["max"] - col["min"]) / (site.NAN - 1), [0, 0.25, 10], atol=1e-3)
    assert [head["columns"][2]["levels"][i] for i in body[-4:]] == list(df.kind)


def test_the_longer_answer_is_counted_from_either_side():
    n = 400
    long_a = np.arange(n) % 2 == 0
    v = pd.DataFrame({"model_a": ["m", "n"] * (n // 2), "model_b": ["n", "m"] * (n // 2), "y": np.where(long_a, 1.0, 0.0), "winner": np.where(long_a, "model_a", "model_b"),
                      "out_a": np.where(long_a, 900, 100), "out_b": np.where(long_a, 100, 900), "group": np.arange(n), "seg": "other", "lang": "en"})
    out = insights.taste(v, pd.DataFrame({"lk_fmt_a": np.ones(n), "lk_fmt_b": np.ones(n)}))
    assert out["length"]["all"][0] == 100 and out["length"]["bins"][-1]["votes"] == n and out["left_side"][0] == 50


@pytest.mark.parametrize("bad", [None, {}, {"turns": "x"}, {"pool": "2026", "prompt": "hi", "turns": 1, "limit": 5, "model_a": "no such model", "model_b": "gpt-4o", "ratio": 3},
                                 {"pool": "2026", "prompt": "hi", "turns": 1, "limit": 5, "model_a": "gemini-2.5-pro", "model_b": "gemini-2.5-flash", "ratio": float("inf")}])
def test_bad_requests_from_a_browser_get_a_message(bad, monkeypatch):
    import streamlit_app
    from types import SimpleNamespace
    state = SimpleNamespace(site=SimpleNamespace(ask=bad))
    monkeypatch.setattr(streamlit_app.st, "session_state", state)
    streamlit_app.answer()
    assert state.answer["error"]
