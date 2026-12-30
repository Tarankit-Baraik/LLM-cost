"""Synthetic fixtures with known answers. No real result is computed here."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from src.data import sources as data
from src.evaluation import policies, replay, report
from src.features import segments
from src.models import bradley_terry


def arena(n=60_000, seed=0):
    """Three models, two prompt types. Model 1 is best on type 0, model 2 on type 1. Model 2 is expensive."""
    rng = np.random.default_rng(seed)
    theta = np.array([[0.0, 0.0], [0.8, -0.4], [0.1, 0.9]])
    kind = rng.integers(0, 2, n)
    a = rng.integers(0, 3, n)
    b = (a + rng.integers(1, 3, n)) % 3
    y = (rng.random(n) < expit(theta[a, kind] - theta[b, kind])).astype(float)
    return theta, kind, a, b, y


def test_fit_recovers_strengths_per_segment():
    theta, kind, a, b, y = arena()
    t = bradley_terry.fit(np.c_[np.ones(len(kind)), kind], a, b, y, 3, ridge=1)
    got = np.stack([t[:, 0], t.sum(1)], 1)
    assert np.allclose(got - got[0], theta - theta[0], atol=0.08)


def test_evaluator_matches_direct_simulation():
    theta, kind, a, b, y = arena()
    s = bradley_terry.fit(np.ones((len(a), 1)), a, b, y, 3, 1)[:, 0]
    price = np.array([1.0, 2.0, 10.0])
    ev = policies.Evaluator(a, b, y, s, price[a], price[b], np.arange(len(a)), np.zeros(len(a)), 3, draws=200)
    router, single = np.where(kind == 0, 1, 2), np.full(len(a), 2)
    r, ref = ev.score(router), ev.score(single)
    out = policies.compare(r, ref)
    assert out["loss"][0] < 0 and out["loss"][2] < 0  # the router is truly better than model 2 alone
    assert out["usd_per_1k"][0] == pytest.approx(6.0, abs=0.15)  # half the prompts at 2, half at 10
    # Truth: the average win rate of each policy over opponents drawn at random.
    def truth(pick):
        return np.mean([[expit(theta[p, k] - theta[o, k]) for o in range(3) if o != p] for p, k in zip(pick[:4000], kind)])
    assert truth(router) > truth(single)


def test_weekly_weights_remove_drift_in_who_plays():
    """Prompt mix and model frequency both change by week; an unweighted average would be badly biased."""
    rng = np.random.default_rng(1)
    n = 80_000
    week = rng.integers(0, 2, n)
    kind = (rng.random(n) < np.where(week == 0, 0.2, 0.8)).astype(int)  # hard prompts are common in week 1
    a = np.where(rng.random(n) < np.where(week == 0, 0.8, 0.1), 0, 1)
    b = np.full(n, 2)
    y = (rng.random(n) < np.where(kind == 1, 0.3, 0.7)).astype(float)
    ev = policies.Evaluator(a, b, y, np.zeros(3), np.where(kind == 1, 5.0, 1.0), np.ones(n), np.arange(n), week, 3, draws=20)
    t, cost, _ = ev.score(np.zeros(n, int))
    assert expit(t[0]) == pytest.approx(0.5, abs=0.015) and cost[0] == pytest.approx(3.0, abs=0.1)


def test_same_policy_has_zero_loss_and_saving():
    _, _, a, b, y = arena(5000)
    ev = policies.Evaluator(a, b, y, np.zeros(3), np.ones(5000), np.ones(5000), np.arange(5000), np.zeros(5000), 3, draws=50)
    r = ev.score(np.full(5000, 1))
    assert policies.compare(r, r)["loss"] == [0, 0, 0] and policies.compare(r, r)["saved_pct"] == [0, 0, 0]


def test_lambda_respects_the_loss_limit():
    gain = np.tile([50.0, 49.0, 40.0], (100, 1))
    cost = np.tile([10.0, 5.0, 1.0], (100, 1))
    rows, ok = np.arange(100), np.array([True, True, True])
    for limit, want in ((0.5, 0), (2, 1), (20, 2)):
        lam = policies.lambda_for_loss(gain, cost, ok, rows, limit)
        assert policies.route(gain, cost, lam, ok)[0] == want


def test_route_never_uses_a_disallowed_model():
    assert policies.route(np.array([[50.0, 99.0]]), np.zeros((1, 2)), 0, np.array([True, False]))[0] == 0


def test_groups_join_shared_sessions_and_repeated_prompts():
    g = data.groups(["s1", "s1", "s2", "s3"], ["a", "b", " B ", "c"])
    assert g[0] == g[1] == g[2] != g[3]


def test_retirement_prefers_published_date_over_deleted_row():
    p = pd.DataFrame([("2025-05-01", "x", None), ("2025-06-01", "x", "2027-01-01"), ("2025-05-01", "y", None),
                      ("2025-05-01", "z", None), ("2025-07-01", "z", None)], columns=["date", "price_key", "deprecation_date"])
    r = data.retirement(p)
    assert str(r["x"].date()) == "2027-01-01" and str(r["y"].date()) == "2025-05-01" and pd.isna(r["z"])


def test_every_candidate_has_a_price_on_the_decision_date():
    p = data.prices()
    assert set(data.catalog().price_key) <= set(p[p.date == "2025-09-01"].price_key)
    assert (p[["usd_in", "usd_out"]] > 0).all().all()


def test_frozen_policy_falls_back_to_its_next_choice():
    plan = np.array([[3.0, 2.0, 1.0], [1.0, 3.0, 2.0]])
    assert replay.frozen_choice(plan, np.array([True, True, True])).tolist() == [0, 1]
    assert replay.frozen_choice(plan, np.array([True, False, True])).tolist() == [0, 2]


def test_segment_model_reads_only_the_prompt():
    text = ["write python code"] * 50 + ["tell me a story"] * 50
    m = segments._fit(segments.VEC.transform(text), np.array(["code"] * 50 + ["creative"] * 50))
    assert m.predict(segments.VEC.transform(["python code please"]))[0] == "code"


def test_report_counts_only_settings_whose_whole_interval_qualifies():
    row = lambda upper, low: {"policy": "segment", "limit": 1, "loss": [1, 0, upper], "saved_pct": [5], "vs_random_mix": [1, low, 2]}
    rows = [row(1.9, 0.1), row(2.1, -0.1), {**row(1, 1), "policy": "one model"}]
    assert report.within_limit(rows) == rows[:1] and report.beats_mix(rows) == rows[:1]


def test_parallel_downloads_of_one_file_do_not_clash(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from src.data.sources import download
    source = tmp_path / "source"
    source.write_bytes(b"x" * 1_000_000)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda _: download(source.as_uri(), tmp_path / "out/file"), range(8)))
    assert (tmp_path / "out/file").read_bytes() == source.read_bytes()
    with pytest.raises(Exception):
        download((tmp_path / "missing").as_uri(), tmp_path / "out/other")
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["file"]
