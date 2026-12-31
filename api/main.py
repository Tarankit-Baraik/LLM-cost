"""HTTP API over src/serve.py. Start with: API_KEYS=your-key uvicorn api.main:app"""
import time
from contextlib import asynccontextmanager
from typing import Literal

from anyio.to_thread import current_default_thread_limiter
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from api.guard import login, stats
from src import serve
from src.config import CFG

S = CFG["serving"]


class Ask(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(min_length=1, max_length=S["max_prompt_chars"], examples=["Write a Python function that merges two sorted lists."])
    turns: int = Field(1, ge=1, le=S["max_turns"], description="User turns in the chat so far, this one included")
    input_tokens: int | None = Field(None, ge=1, le=2_000_000, description="Tokens sent to the model. Estimated from the prompt if left out")


class Pair(Ask):
    model_a: str = Field(max_length=100, examples=["gemini-2.5-pro"])
    model_b: str = Field(max_length=100, examples=["gemini-2.5-flash"])


class Choice(Ask):
    max_loss: float = Field(CFG["routing"]["main_limit"], ge=0, le=50, description="Quality you accept to lose, in points of win rate")
    pool: Literal["2025", "2026"] = Field("2025", description="2025: models tested on votes. 2026: models on sale now, from published ratings, which understate real quality gaps")
    hidden_ratio: float | None = Field(None, ge=1, le=S["max_hidden_ratio"], description="2026 pool only: billed over visible output tokens for reasoning models")


@asynccontextmanager
async def lifespan(app):
    current_default_thread_limiter().total_tokens = CFG["api"]["parallel"]
    serve.predict("warm up", *serve.bundle()["tables"].models[:2])  # loads every model before the first request
    yield


app = FastAPI(title="LLM-cost", version="2.1.0", lifespan=lifespan,
              description="Predicts which of two models a person will prefer, how many tokens each will write, and which model to use. Prompts are not stored or logged. "
                          "Every endpoint except /health needs a key in the X-API-Key header.")


@app.middleware("http")
async def count(request: Request, call_next):
    start, code = time.perf_counter(), 500
    try:
        response = await limit_body(request, call_next)
        code = response.status_code
        response.headers["X-Content-Type-Options"], response.headers["Cache-Control"] = "nosniff", "no-store"
        return response
    finally:
        path = request.url.path  # unknown paths share one name, so a scan cannot fill the memory
        stats.request(path if path in ("/health", "/metrics", "/predict", "/recommend") else "other", code, time.perf_counter() - start)


async def limit_body(request: Request, call_next):
    size = request.headers.get("content-length", "0")
    if "transfer-encoding" in request.headers or not size.isdigit() or int(size) > S["max_body_bytes"]:
        return JSONResponse({"detail": "The request body is too large or has no length."}, 413)
    return await call_next(request)


def _run(f, q, *args):
    try:
        out = f(q.prompt, *args)
        stats.prompt(out["prompt_type"], out["english"], len(q.prompt.strip()))
        return out
    except ValueError as error:
        raise HTTPException(422, str(error)) from None


@app.get("/health")
def health():
    b = serve.bundle()
    return {"status": "ok", "votes_until": b["votes_until"], "router": "new models" if b["use_new_models"] else "prompt-type table (v1)",
            "models_2025": b["tables"].models, "models_2026": len(serve.current())}


@app.get("/metrics", dependencies=[Depends(login)])
def metrics():
    """Requests, errors, speed and drift since the last start. Counts only."""
    return stats.report()


@app.post("/predict", dependencies=[Depends(login)])
def predict(q: Pair):
    return _run(serve.predict, q, q.model_a, q.model_b, q.turns, q.input_tokens)


@app.post("/recommend", dependencies=[Depends(login)])
def recommend(q: Choice):
    return _run(serve.recommend, q, q.max_loss, q.pool, q.turns, q.input_tokens, q.hidden_ratio)
