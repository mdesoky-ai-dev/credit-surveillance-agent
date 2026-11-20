"""Step 8a: the tools the credit agent can call.

Five wrap the Unity Catalog functions (fixed, read-only queries over gold), and one
searches filing text through the Vector Search index, filtered to one issuer.
Each docstring is the tool description the model reads when choosing a tool.

Every tool validates its inputs and returns JSON text. Errors come back as
{"error": ...} instead of raising, so the agent can recover and try again.
"""

from __future__ import annotations

import json
from typing import Any, get_args

from langchain_core.tools import tool

from src.config import ISSUERS, Layer, RatingBucket, get_settings
from src.db import SqlError, get_client, run_sql_dicts
from src.tools.vector_index import INDEX_NAME

VALID_TICKERS = frozenset(i.ticker for i in ISSUERS)
VALID_BUCKETS = frozenset(get_args(RatingBucket))
MAX_TEXT_CHARS = 1_500  # per search hit, to keep the model's context focused


def _gold(name: str) -> str:
    return f"{get_settings().schema_name(Layer.GOLD)}.{name}"


def _clean(value: Any) -> Any:
    """The SQL API returns text; turn numbers back into numbers for the model."""
    if not isinstance(value, str):
        return value
    if value.startswith("[") or value.startswith("{"):
        try:
            return json.loads(value)  # arrays such as watch_reasons
        except json.JSONDecodeError:
            return value
    try:
        number = float(value)
    except ValueError:
        return value
    if number.is_integer():
        return int(number)  # 53, not 53.0
    return round(number, 4) if abs(number) < 1_000 else round(number)


def _result(rows: list[dict[str, Any]]) -> str:
    return json.dumps([{k: _clean(v) for k, v in row.items()} for row in rows])


def _error(message: str) -> str:
    return json.dumps({"error": message})


def _check_ticker(ticker: str) -> str | None:
    if ticker.upper() not in VALID_TICKERS:
        return f"Unknown ticker {ticker!r}. Valid tickers: {', '.join(sorted(VALID_TICKERS))}"
    return None


def _query(sql: str, params: dict[str, str | None]) -> str:
    try:
        return _result(run_sql_dicts(sql, params))
    except SqlError as exc:
        return _error(f"Query failed: {exc}")


@tool
def list_watchlist() -> str:
    """List every issuer currently flagged by at least one surveillance rule, with key
    ratios and its watch reasons, most flagged first. Start here to decide which
    issuers need a closer look."""
    return _query(f"SELECT * FROM {_gold('list_watchlist')}()", {})


@tool
def get_issuer_profile(ticker: str) -> str:
    """Current credit profile for one issuer: latest trailing-12-month leverage
    (debt/EBITDA) and EBIT interest coverage with 1-year changes, debt and cash ratios,
    how old the financials are, its rating segment's latest spread signal, and its
    watch reasons. Ratios are not meaningful for Financials sector issuers (banks).

    Args:
        ticker: Issuer stock ticker, for example PFE.
    """
    if problem := _check_ticker(ticker):
        return _error(problem)
    return _query(f"SELECT * FROM {_gold('get_issuer_profile')}(:ticker)", {"ticker": ticker})


@tool
def get_issuer_history(ticker: str, num_quarters: int = 8) -> str:
    """Quarterly history of one issuer's credit metrics, most recent first: total debt,
    trailing-12-month revenue and EBITDA, leverage, interest coverage, and debt and cash
    ratios. Use it to judge whether credit quality is improving or deteriorating.

    Args:
        ticker: Issuer stock ticker, for example PFE.
        num_quarters: How many recent quarters to return (1 to 12).
    """
    if problem := _check_ticker(ticker):
        return _error(problem)
    n = max(1, min(int(num_quarters), 12))
    return _query(
        f"SELECT * FROM {_gold('get_issuer_history')}(:ticker, cast(:n AS INT))",
        {"ticker": ticker, "n": str(n)},
    )


@tool
def get_segment_signal(bucket: str, num_days: int = 20) -> str:
    """Daily credit-spread signal for one rating segment, most recent first: spread in
    basis points, 20-trading-day change, the segment's widening threshold, level
    percentile within its 3-year range (0 tightest, 1 widest), z-score of the change,
    and the widening flag. Get an issuer's segment from its rating_bucket.

    Args:
        bucket: Rating segment: IG, BBB, BB, HY, or CCC.
        num_days: How many recent trading days to return (1 to 60).
    """
    if bucket.upper() not in VALID_BUCKETS:
        return _error(f"Unknown bucket {bucket!r}. Valid: {', '.join(sorted(VALID_BUCKETS))}")
    n = max(1, min(int(num_days), 60))
    return _query(
        f"SELECT * FROM {_gold('get_segment_signal')}(:bucket, cast(:n AS INT))",
        {"bucket": bucket, "n": str(n)},
    )


@tool
def get_market_rates(num_days: int = 5) -> str:
    """Recent US Treasury yields (2, 5 and 10 year) and the 10-year minus 2-year curve
    spread, in percent, most recent first. Higher yields raise refinancing costs for
    weaker issuers; a negative 10Y-2Y spread (inverted curve) is a recession warning.

    Args:
        num_days: How many recent trading days to return (1 to 60).
    """
    n = max(1, min(int(num_days), 60))
    return _query(f"SELECT * FROM {_gold('get_market_rates')}(cast(:n AS INT))", {"n": str(n)})


@tool
def search_filings(ticker: str, question: str, num_results: int = 5) -> str:
    """Search one issuer's latest 10-K and 10-Q text (Risk Factors and MD&A) for the
    passages most relevant to a question, for example "debt maturities and refinancing"
    or "covenant compliance". Returns the passages with their filing, section, and
    chunk_id so they can be quoted and cited.

    Args:
        ticker: Issuer stock ticker, for example PFE.
        question: What to look for, in plain words.
        num_results: How many passages to return (1 to 8).
    """
    if problem := _check_ticker(ticker):
        return _error(problem)
    n = max(1, min(int(num_results), 8))
    try:
        resp = get_client().vector_search_indexes.query_index(
            index_name=_gold(INDEX_NAME),
            columns=["chunk_id", "form", "section", "filing_date", "chunk_text"],
            query_text=question,
            num_results=n,
            filters_json=json.dumps({"ticker": ticker.upper()}),
        )
    except Exception as exc:  # the search service can be stopped or still syncing
        return _error(f"Filing search failed: {exc}")

    names = [c.name for c in resp.manifest.columns] if resp.manifest and resp.manifest.columns else []
    rows = resp.result.data_array if resp.result and resp.result.data_array else []
    hits = []
    for row in rows:
        hit = dict(zip(names, row))
        hit["chunk_text"] = str(hit.get("chunk_text", ""))[:MAX_TEXT_CHARS]
        hits.append(hit)
    return _result(hits)


ALL_TOOLS = [
    list_watchlist,
    get_issuer_profile,
    get_issuer_history,
    get_segment_signal,
    get_market_rates,
    search_filings,
]


if __name__ == "__main__":
    # Quick manual check: python -m src.agent.tools
    print(get_issuer_profile.invoke({"ticker": "PFE"})[:400], "\n")
    print(search_filings.invoke({"ticker": "PFE", "question": "debt refinancing"})[:400])
