"""The live functions, the API and every dashboard page, against the committed artifacts."""
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from src import serve
from src.config import ARTIFACTS, ROOT

pytestmark = pytest.mark.skipif(not (ARTIFACTS / "serving.joblib").exists(), reason="run python -m src.pipeline first")
ASK = {"prompt": "Write a Python function that merges two sorted lists.", "model_a": "gemini-2.5-pro", "model_b": "gpt-4.1-mini-2025-04-14"}


@pytest.fixture(scope="module")
def client():
    from api.main import app
    with TestClient(app) as c:
        yield c


def test_api_and_library_agree(client):
    when = "2025-07-25T12:00:00"
    p = serve.predict(ASK["prompt"], ASK["model_a"], ASK["model_b"], when=when)
    q = serve.predict(ASK["prompt"], ASK["model_b"], ASK["model_a"], when=when)
    assert p["probability_a"] + q["probability_a"] == pytest.approx(1, abs=1e-6)
    assert p["interval"][0] < p["probability_a"] < p["interval"][1]
    assert sum(c["log_odds"] for c in p["explanation"]["contributions"]) == pytest.approx(p["explanation"]["log_odds"])
    got = client.post("/predict", json=ASK).json()
    assert got["probability_a"] == pytest.approx(p["probability_a"], abs=0.05)  # only the clock differs
    assert got["prompt_type"] == "code" and got["english"]


@pytest.mark.parametrize("pool", ["2025", "2026"])
def test_recommendation_saves_money_when_loss_is_allowed(client, pool):
    r = client.post("/recommend", json={"prompt": ASK["prompt"], "pool": pool, "max_loss": 5})
    assert r.status_code == 200
    r = r.json()
    chosen = next(c for c in r["candidates"] if c["model"] == r["model"])
    best = next(c for c in r["candidates"] if c["model"] == r["best_single_model"])
    assert chosen["usd_per_1k_answers"] <= best["usd_per_1k_answers"]


@pytest.mark.parametrize("change, code", [({"prompt": ""}, 422), ({"prompt": "   "}, 422), ({"prompt": "x" * 20001}, 422), ({"model_a": "nope"}, 422),
                                          ({"model_a": ASK["model_b"]}, 422), ({"turns": 0}, 422), ({"extra": 1}, 422), ({"prompt": "x" * 300000}, 413)])
def test_bad_requests_are_refused(client, change, code):
    assert client.post("/predict", json=ASK | change).status_code == code


def test_live_router_is_the_tested_one():
    b = serve.bundle()
    r = serve.recommend(ASK["prompt"], when="2025-07-25T12:00:00")
    assert r["prompt_type"] == "code" and r["english"]
    assert b["use_new_models"] == (r["method"] == "new models")
    if not b["use_new_models"]:  # version 1's table was tested with average lengths, not with the new length model
        got = {c["model"]: c["expected_tokens"] for c in r["candidates"]}
        assert got == {m: b["table_tokens"][i, 0] for i, m in enumerate(b["tables"].models) if b["allowed"][i]}


def test_untested_loss_limit_is_refused(client):
    assert client.post("/recommend", json={"prompt": "hi", "max_loss": 4}).status_code == 422
    assert client.post("/recommend", json={"prompt": "hi", "max_loss": 4, "pool": "2026", "hidden_ratio": 2}).status_code == 200
    assert client.post("/recommend", json={"prompt": "hi", "hidden_ratio": 2}).status_code == 422


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


@pytest.mark.parametrize("page", sorted(p.name for p in (ROOT / "app").glob("*.py") if p.name != "common.py"))
def test_every_page_loads(page):
    a = AppTest.from_file(str(ROOT / "app" / page), default_timeout=60).run()
    assert not a.exception, a.exception[0].message
