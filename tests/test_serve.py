"""The live functions, the API and every dashboard page, against the committed artifacts."""
import os

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from src import serve
from src.config import ARTIFACTS, ROOT

pytestmark = pytest.mark.skipif(not (ARTIFACTS / "serving.joblib").exists(), reason="run python -m src.pipeline first")
ASK = {"prompt": "Write a Python function that merges two sorted lists.", "model_a": "gemini-2.5-pro", "model_b": "gpt-4.1-mini-2025-04-14"}


@pytest.fixture(scope="module")
def client():
    os.environ["API_KEYS"] = "old-key, test-key"
    from api import guard
    from api.main import app
    guard.limiter.limits = {60: 10**6}
    with TestClient(app, headers={"X-API-Key": "test-key"}) as c:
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


def test_health_needs_no_key(client):
    r = client.get("/health", headers={"X-API-Key": ""})
    assert r.json()["status"] == "ok" and r.headers["x-content-type-options"] == "nosniff"


@pytest.mark.parametrize("path", ["/predict", "/recommend", "/metrics"])
def test_login(client, path, monkeypatch):
    call = lambda key: client.request("GET" if path == "/metrics" else "POST", path, json=None if path == "/metrics" else {"prompt": "hi"}, headers={"X-API-Key": key}).status_code
    assert [call(k) for k in ("", "wrong", "old-key, test-key", "tést".encode())] == [401] * 4
    assert call("old-key") not in (401, 503) and call("test-key") not in (401, 503)
    monkeypatch.setenv("API_KEYS", " , ")
    assert call("") == 503 and call("test-key") == 503  # no key set must close the API, not open it


def test_every_route_but_health_and_docs_needs_a_key(client):
    from api.guard import login
    from api.main import app
    open_routes = {r.path for r in app.routes if login not in [d.call for d in getattr(getattr(r, "dependant", None), "dependencies", [])]}
    assert open_routes == {"/health", "/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"}


def test_rate_limit(client, monkeypatch):
    from api import guard
    monkeypatch.setattr(guard, "limiter", guard.Limiter({60: 2, 86400: 3}))
    assert [client.get("/metrics").status_code for _ in range(3)] == [200, 200, 429]
    r = client.get("/metrics")
    assert 0 < int(r.headers["retry-after"]) <= 61
    assert client.get("/metrics", headers={"X-API-Key": "old-key"}).status_code == 200  # each key has its own allowance
    limit = guard.Limiter({60: 2, 86400: 3})
    assert [limit.wait("a", t) > 0 for t in (0, 1, 2, 60, 61, 62, 86401)] == [False, False, True, False, True, True, False]


def test_metrics_count_requests_and_drift_but_no_text(client):
    before = client.get("/metrics").json()
    client.post("/recommend", json={"prompt": "a very secret prompt"})
    client.get("/some/unknown/path")
    after = client.get("/metrics")
    assert after.json()["prompts"] == before["prompts"] + 1
    assert after.json()["requests"]["/recommend 200"] == before["requests"].get("/recommend 200", 0) + 1
    assert "secret" not in after.text and "unknown" not in after.text and after.json()["server_errors"] == before["server_errors"]


@pytest.mark.parametrize("page", sorted(p.name for p in (ROOT / "app").glob("*.py") if p.name != "common.py"))
def test_every_page_loads(page):
    a = AppTest.from_file(str(ROOT / "app" / page), default_timeout=60).run()
    assert not a.exception, a.exception[0].message
