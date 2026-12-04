"""Step 11: an MCP server for the credit surveillance tools.

Lets any MCP client (Claude Desktop, Claude Code, and others) call the same governed
tools the agent uses: the watchlist, issuer profiles and history, segment spread
signals, Treasury rates, and filing search. It also exposes the full agent as
review_credit, which returns a cited credit note with its quotes checked.

Runs over stdio on your machine, with credentials from .env.

Run or test from the project root:
    python -m src.mcp_server.server
    npx @modelcontextprotocol/inspector python -m src.mcp_server.server

Claude Desktop can also launch it by file path (see README), since it does not set
the working directory.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Allow launching by file path from any folder: put the project root on the import
# path and make it the working directory, so `src` imports and .env both resolve.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from mcp.server.mcpserver import MCPServer  # noqa: E402  (mcp SDK 2.x)

from src.agent import tools  # noqa: E402
from src.agent.graph import DEFAULT_MODEL  # noqa: E402
from src.agent.tracing import traced_run  # noqa: E402

mcp = MCPServer(
    "credit-surveillance",
    instructions=(
        "Credit surveillance data for a watchlist of US corporate bond issuers, from SEC "
        "filings and FRED spreads on Databricks. Start with list_watchlist or "
        "get_issuer_profile. Spreads are segment-level (by rating bucket), not issuer "
        "bonds. Ratios are not meaningful for banks. Cite filing passages by chunk_id. "
        "Outputs are for analyst review, not investment advice."
    ),
)


@mcp.tool()
def list_watchlist() -> str:
    """Issuers currently flagged by at least one surveillance rule, with key ratios and
    watch reasons, most flagged first. Start here to see who needs a closer look."""
    return tools.list_watchlist.invoke({})


@mcp.tool()
def get_issuer_profile(ticker: str) -> str:
    """Current credit profile for one issuer: TTM leverage and interest coverage with
    1-year changes, total debt and EBITDA with their 1-year percent changes, debt and
    cash ratios, the age of the financials, its segment spread signal, and watch reasons.

    Args:
        ticker: Issuer stock ticker, for example PFE.
    """
    return tools.get_issuer_profile.invoke({"ticker": ticker})


@mcp.tool()
def get_issuer_history(ticker: str, num_quarters: int = 8) -> str:
    """Quarterly history of one issuer's credit metrics, most recent first.

    Args:
        ticker: Issuer stock ticker, for example PFE.
        num_quarters: How many recent quarters to return (1 to 12).
    """
    return tools.get_issuer_history.invoke({"ticker": ticker, "num_quarters": num_quarters})


@mcp.tool()
def get_segment_signal(bucket: str, num_days: int = 20) -> str:
    """Daily credit spread signal for one rating segment, most recent first: spread in
    bps, 20-day change, widening threshold, 3-year percentile, z-score, widening flag.

    Args:
        bucket: Rating segment: IG, BBB, BB, HY, or CCC.
        num_days: How many recent trading days to return (1 to 60).
    """
    return tools.get_segment_signal.invoke({"bucket": bucket, "num_days": num_days})


@mcp.tool()
def get_market_rates(num_days: int = 5) -> str:
    """Recent 2, 5 and 10 year Treasury yields and the 10Y-2Y curve spread, in percent.

    Args:
        num_days: How many recent trading days to return (1 to 60).
    """
    return tools.get_market_rates.invoke({"num_days": num_days})


@mcp.tool()
def search_filings(ticker: str, question: str, num_results: int = 5) -> str:
    """Search one issuer's latest 10-K and 10-Q text (Risk Factors and MD&A) for the
    passages most relevant to a question. Returns passages with their chunk_id.

    Args:
        ticker: Issuer stock ticker, for example PFE.
        question: What to look for, in plain words, for example "debt maturities".
        num_results: How many passages to return (1 to 8).
    """
    return tools.search_filings.invoke(
        {"ticker": ticker, "question": question, "num_results": num_results}
    )


@mcp.tool()
def review_credit(question: str) -> str:
    """Run the full credit agent and return a cited credit note (verdict, key metrics,
    market context, filing evidence, caveats). Every quote is checked against its cited
    filing chunk; failures are marked [unverified quote]. Takes 15 to 60 seconds.

    Args:
        question: For example "Review PFE" or "Which issuers need attention and why?".
    """
    return traced_run(question, model=DEFAULT_MODEL, verbose=False)


if __name__ == "__main__":
    mcp.run()  # stdio transport
