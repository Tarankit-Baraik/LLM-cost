"""HTTP API over src/serve.py. Start with: uvicorn api.main:app"""
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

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
    pool: Literal["2025", "2026"] = Field("2025", description="2025: models tested on votes. 2026: models on sale now, ratings only")
    hidden_ratio: float | None = Field(None, ge=1, le=20, description="2026 pool only: billed over visible output tokens for reasoning models")


@asynccontextmanager
async def lifespan(app):
    serve.predict("warm up", *serve.bundle()["tables"].models[:2])  # loads every model before the first request
    yield


app = FastAPI(title="LLM-cost", version="2.0.0", lifespan=lifespan,
              description="Predicts which of two models a person will prefer, how many tokens each will write, and which model to use. Prompts are not stored or logged.")


@app.middleware("http")
async def limit_body(request: Request, call_next):
    size = request.headers.get("content-length", "0")
    if "transfer-encoding" in request.headers or not size.isdigit() or int(size) > S["max_body_bytes"]:
        return JSONResponse({"detail": "The request body is too large or has no length."}, 413)
    return await call_next(request)


def _run(f, *args, **kwargs):
    try:
        return f(*args, **kwargs)
    except ValueError as error:
        raise HTTPException(422, str(error)) from None


@app.get("/health")
def health():
    b = serve.bundle()
    return {"status": "ok", "votes_until": b["votes_until"], "router": "new models" if b["use_new_models"] else "prompt-type table (v1)",
            "models_2025": b["tables"].models, "models_2026": len(b["current"])}


@app.post("/predict")
def predict(q: Pair):
    return _run(serve.predict, q.prompt, q.model_a, q.model_b, q.turns, q.input_tokens)


@app.post("/recommend")
def recommend(q: Choice):
    return _run(serve.recommend, q.prompt, q.max_loss, q.pool, q.turns, q.input_tokens, q.hidden_ratio)
