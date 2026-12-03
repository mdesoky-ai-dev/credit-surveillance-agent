"""Step 10a: a FastAPI service around the credit agent.

Endpoints:
    GET  /                    the browser page (src/api/static/index.html)
    GET  /health              is the service up
    GET  /watchlist           issuers flagged by the surveillance rules (no LLM)
    GET  /issuers/{ticker}    one issuer's credit profile (no LLM)
    POST /review              run the agent on a question; returns the checked credit note
                              (requires header X-Access-Code when ACCESS_CODE is set)

Run locally from the project root:
    uvicorn src.api.main:app --reload
Then open http://127.0.0.1:8000/docs to try each endpoint.
"""

from __future__ import annotations

import json
import secrets
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.agent.graph import DEFAULT_MODEL, FALLBACK_MODEL
from src.agent.guardrails import UNVERIFIED_TAG
from src.agent.tools import get_issuer_profile, list_watchlist
from src.agent.tracing import traced_run
from src.config import get_settings

ALLOWED_MODELS = (DEFAULT_MODEL, FALLBACK_MODEL)
STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="Credit Surveillance Agent",
    description="Cited credit notes on US corporate issuers, built on Databricks. "
    "Every note requires analyst review before any action.",
    version="0.1.0",
)


class ReviewRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=["Review PFE"])
    model: str = Field(default=DEFAULT_MODEL, examples=list(ALLOWED_MODELS))


class ReviewResponse(BaseModel):
    question: str
    model: str
    answer: str
    unverified_quotes: int
    seconds: float


def _parse_tool(result: str) -> Any:
    """Tools return JSON text; errors come back as {"error": ...}."""
    data = json.loads(result)
    if isinstance(data, dict) and "error" in data:
        raise HTTPException(status_code=400, detail=data["error"])
    return data


def check_access(code: str | None) -> None:
    """Require the access code when one is configured (each review costs LLM calls)."""
    expected = get_settings().access_code
    if expected is None:
        return  # no code configured, for example when running locally
    if code is None or not secrets.compare_digest(code, expected.get_secret_value()):
        raise HTTPException(status_code=401, detail="Invalid or missing access code")


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    """The browser page: watchlist, question box, and the rendered credit note."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/watchlist")
def watchlist() -> list[dict[str, Any]]:
    return _parse_tool(list_watchlist.invoke({}))


@app.get("/issuers/{ticker}")
def issuer(ticker: str) -> dict[str, Any]:
    rows = _parse_tool(get_issuer_profile.invoke({"ticker": ticker}))
    if not rows:
        raise HTTPException(status_code=404, detail=f"No profile for {ticker.upper()}")
    return rows[0]


@app.post("/review", response_model=ReviewResponse)
def review(
    req: ReviewRequest, x_access_code: str | None = Header(default=None)
) -> ReviewResponse:
    """Run the agent. A plain def, so FastAPI runs it in a worker thread."""
    check_access(x_access_code)
    if req.model not in ALLOWED_MODELS:
        raise HTTPException(status_code=400, detail=f"model must be one of {ALLOWED_MODELS}")
    start = time.perf_counter()
    answer = traced_run(req.question, model=req.model, verbose=False)
    return ReviewResponse(
        question=req.question,
        model=req.model,
        answer=answer,
        # count tags placed right after a citation's "]", not the one in the caveat line
        unverified_quotes=answer.count("]" + UNVERIFIED_TAG),
        seconds=round(time.perf_counter() - start, 1),
    )
