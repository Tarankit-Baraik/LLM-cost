"""The 2026 vote test, traffic drift, the own-traffic check and the monthly refresh."""
import numpy as np
import pandas as pd
import pytest

from src import own_traffic, refresh, serve, traffic
from src.config import CFG
from src.evaluation import votes_2026 as v26


def test_vote_names_find_their_rating():
    find = v26.matcher(["Claude Opus 5.5 (High)", "claude-opus-5.5", "GPT-6 Luna (Max)"])  # best rated first
    assert find("claude-opus-5.5-webdev") == "claude-opus-5.5"
    assert find("gpt-6-luna-high") == "GPT-6 Luna (Max)"
    assert find("private-model-x") is None and find("gpt-6") is None


def test_good_ratings_pass_and_reversed_ratings_fail(monkeypatch):
    rng, names, rating = np.random.default_rng(0), ["alpha", "beta", "gamma"], np.array([1500.0, 1400.0, 1200.0])
    a, b = np.array([rng.permutation(3)[:2] for _ in range(3000)]).T
    win = rng.random(3000) < 1 / (1 + 10 ** ((rating[b] - rating[a]) / 400))
    votes = pd.DataFrame({"session": np.arange(3000).astype(str), "model_a": np.take(names, a), "model_b": np.take(names, b), "winner": np.where(win, "model_a", "model_b")})
    index = {"alpha": [("x/alpha", 1, 100)], "beta": [("x/beta", 1, 10)], "gamma": [("x/gamma", 1, 1)]}
    table = lambda r: pd.concat([pd.DataFrame({"category": c, "model_name": names, "organization": "x", "rating": r}) for c in ("coding", "overall")])
    monkeypatch.setitem(v26.V, "draws", 50)
    good = v26.check(votes, table(rating), index, {"tokens_in": 100, "tokens_out": 100})
    assert good["ratings_carry_over"] and good["slope"][0] == pytest.approx(1, abs=0.15) and good["best"] == "alpha"
    assert [x["pick"] for x in good["limits"]] == ["alpha"] * 3  # 100 rating points cost 14 points of quality, more than any limit
    assert not v26.check(votes, table(-rating), index, {"tokens_in": 100, "tokens_out": 100})["ratings_carry_over"]


def test_psi():
    assert traffic.psi([0.5, 0.5], [0.5, 0.5]) == 0
    assert traffic.level(traffic.psi([0.9, 0.1], [0.1, 0.9])) == "large"
    facts = [traffic.describe("code", True, 10)] * 3 + [traffic.describe("math", False, 9999)]
    assert traffic.shares(facts)["prompt_type"] == {"code": 0.75, "math": 0.25, "creative": 0, "other": 0}
    assert traffic.shares(facts)["characters"][f"over {traffic.BINS[-1]}"] == 0.25


def test_refresh_adds_months_and_drops_a_date_inside_a_month(monkeypatch):
    known = pd.Series({"2026-11-01": "a", "2026-12-01": "b", "2026-12-28": "c"}, name="commit").rename_axis("date")
    monkeypatch.setattr(refresh.sources, "price_commits", lambda dates, since: {d: "f" * 40 for d in dates})
    assert refresh.add_months(known, "2026-12-31") is known
    assert refresh.add_months(known, "2027-02-10").to_dict() == {"2026-11-01": "a", "2026-12-01": "b", "2027-01-01": "f" * 12, "2027-02-01": "f" * 12}
    monkeypatch.setattr(refresh.sources, "price_commits", lambda dates, since: {d: "" for d in dates})
    with pytest.raises(ValueError):
        refresh.add_months(known, "2027-01-10")


def log(**change):
    model = serve.current().sort_values("overall", ascending=False).model.iloc[0]
    return pd.DataFrame({"prompt": ["Write a poem about rain."] * 5, "model": model, "output_tokens": 100, "billed_output_tokens": 400} | change)


def test_own_traffic(tmp_path, monkeypatch):
    monkeypatch.setitem(own_traffic.O, "min_rows", 5)
    log().to_csv(tmp_path / "a.csv")
    log().to_json(tmp_path / "a.jsonl", orient="records", lines=True)
    for f in ("a.csv", "a.jsonl"):
        t, dropped = own_traffic.read(tmp_path / f)
        r = own_traffic.check(t, 5)
        assert dropped == 0 and r["matched"] == 5 and list(r["hidden_tokens"]["by_model"].values()) == [4]
        assert r["advice"]["usd_per_1k_advised"] <= r["advice"]["usd_per_1k_now"] and "poem" not in str(r)
    assert own_traffic.hidden(log(model="GPT-6 Luna (Max)", billed_output_tokens=100))["not_in_your_bill_column"] == ["GPT-6 Luna (Max)"]
    with pytest.raises(ValueError, match="fewer output tokens"):
        own_traffic.hidden(log(billed_output_tokens=50))
    with pytest.raises(ValueError, match="usable rows"):
        log(output_tokens=0).to_csv(tmp_path / "b.csv")
        own_traffic.read(tmp_path / "b.csv")
    with pytest.raises(ValueError, match="lacks"):
        log().drop(columns="model").to_csv(tmp_path / "c.csv")
        own_traffic.read(tmp_path / "c.csv")
