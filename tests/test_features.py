"""Leakage and symmetry checks on synthetic votes."""
import numpy as np
import pandas as pd
import pytest

from src.features import build, history

N, MODELS = 3000, 5


@pytest.fixture(scope="module")
def votes():
    r = np.random.default_rng(0)
    a = r.integers(0, MODELS, N)
    d = dict(day=np.sort(r.integers(0, 40, N)), a=a, b=(a + r.integers(1, MODELS, N)) % MODELS, y=r.choice([0, 0.5, 1], N),
             bad=r.integers(0, 2, N).astype(float), seg=r.integers(0, 8, N), topic=r.integers(0, 3, N),
             len_a=r.integers(1, 900, N), len_b=r.integers(1, 900, N), fmt_a=r.integers(0, 50, N), fmt_b=r.integers(0, 50, N))
    return d


def tables(d):
    t, cells, h2h = history.build(**d, n=MODELS, n_seg=8, n_topic=3)
    price = np.tile(np.arange(MODELS) ** 2 - 3.0, (len(h2h), 1))
    return build.Tables(["claude-x", "gpt-x", "gemini-x", "qwen-x", "zzz"], t, cells, h2h, price, price)


def context(n):
    cols = ["ps_log_chars", "pt_code", "pt_math", "pt_creative", "pt_english", "pc_00", "tm_hour_sin"]
    return pd.DataFrame(np.random.default_rng(1).random((n, len(cols))), columns=cols)


def test_changing_votes_from_a_day_on_never_changes_features_up_to_that_day(votes):
    cut = 20
    later = votes["day"] >= cut
    changed = {k: v.copy() for k, v in votes.items()}
    for k in ("y", "bad", "len_a", "len_b", "fmt_a", "fmt_b"):
        changed[k][later] = changed[k][later][::-1] * 0.5
    args = lambda d: (context(N), d["day"], d["seg"], d["topic"], d["a"], d["b"])
    old, new = tables(votes).pair(*args(votes)), tables(changed).pair(*args(changed))
    early = votes["day"] <= cut  # includes the first changed day: its votes must not see each other
    pd.testing.assert_frame_equal(old[early], new[early])
    assert not old[~early].equals(new[~early])


def test_running_rate_matches_a_direct_count(votes):
    t = tables(votes).t["h_rate"]
    past = votes["day"] < 15
    won = votes["y"][past & (votes["a"] == 2)].sum() + (1 - votes["y"][past & (votes["b"] == 2)]).sum()
    met = (past & ((votes["a"] == 2) | (votes["b"] == 2))).sum()
    k = history.F["smoothing"]["model"]
    assert t[15, 2] == pytest.approx((won + k / 2) / (met + k))


def test_swapping_a_and_b_flips_every_model_column(votes):
    t, c = tables(votes), context(N)
    rest = votes["day"], votes["seg"], votes["topic"]
    x, back = t.pair(c, *rest, votes["a"], votes["b"]), t.pair(c, *rest, votes["b"], votes["a"])
    pd.testing.assert_frame_equal(build.flip(x), back, atol=1e-5)


def test_every_model_name_has_a_provider():
    assert build.provider("claude-opus-4-20250514") == "anthropic" and build.provider("kimi-k2") == "other"


def test_small_tokenizer_matches_the_training_one():
    from src.config import CACHE
    from src.features import prompt
    if not (CACHE / "e5/tokenizer.json").exists():
        pytest.skip("embedding files not downloaded")
    texts = ["query: " + t for t in ("Hello world", "trailing space ", "def f(x):\n    return x**2", "Wie spät ist es?", "你好,世界", "مرحبا", "word " * 300, "🙂")]
    assert prompt.small_token_ids(texts) == prompt.token_ids(texts)
