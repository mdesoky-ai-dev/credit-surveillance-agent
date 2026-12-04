# Credit Surveillance Agent

An AI agent that monitors a watchlist of US corporate bond issuers and writes cited
credit notes. It combines SEC filings and Federal Reserve (FRED) spread data in a
Databricks lakehouse, exposes the data through governed tools, and checks every filing
quote against its source before an analyst sees the note.

**Live demo:** `https://credit-surveillance-agent.onrender.com/` (access code available on request)

> Every note ends with "Analyst review required before any action." The agent supports
> a credit analyst; it does not make decisions or give investment advice.

---

## What it does

Ask *"Review PFE"* and the agent:

1. pulls the issuer's credit profile (leverage, interest coverage, debt and EBITDA
   changes) and quarterly trend from gold tables
2. checks its rating segment's spread signal (level, 20-day change, 3-year percentile)
3. searches the latest 10-K and 10-Q for passages that explain what it found
4. writes a credit note: **Verdict** (Stable / Monitor / Elevated concern), **Key
   metrics**, **Market context**, **Filing evidence** with `[chunk_id]` citations, and
   **Data caveats**
5. verifies each quote word for word against the cited filing chunk, and marks any that
   fail as `[unverified quote]`

Example (abridged):

```
Verdict: Elevated concern - leverage has risen sharply while interest coverage has
fallen, driven by a steep EBITDA decline.

Key metrics
- Leverage (Debt/EBITDA): 4.65x vs 3.33x a year ago
- Interest coverage: 2.57x vs 4.39x a year ago
- Debt: $62.7 bn (+1.55%); EBITDA (TTM): $13.5 bn (-27.4%)
Driver: leverage rose mainly because EBITDA fell, not because of new borrowing.

Filing evidence
- "Total revenues decreased $1.0 billion, or 2%, to $62.6 billion in 2025..."
  [PFE|0000078003-26-000026|mdna|0005]

Analyst review required before any action.
```

---

## Architecture

```mermaid
flowchart LR
    FRED[FRED API<br/>spreads, Treasuries] --> B
    SEC[SEC EDGAR<br/>XBRL facts, filings] --> B
    subgraph Databricks
        B[Bronze<br/>raw] --> S[Silver<br/>clean, chunked]
        S --> G[Gold<br/>metrics, signals, watchlist]
        G --> UC[Unity Catalog<br/>SQL functions]
        S --> VS[Vector Search<br/>filing chunks]
        FM[Foundation Model API<br/>gpt-oss-120b]
        ML[MLflow<br/>traces, evals]
    end
    UC --> T[Agent tools]
    VS --> T
    T --> A[LangGraph agent]
    FM --> A
    A --> GR[Quote guardrail]
    GR --> API[FastAPI + web page<br/>on Render]
    T --> MCP[MCP server<br/>Claude Desktop]
    A -.-> ML
```

### Data layers

| Layer | Table | Contents |
|---|---|---|
| Bronze | `fred_raw` | raw FRED series (ICE BofA OAS by rating, Treasury yields) |
| Bronze | `edgar_facts_raw` | raw XBRL facts per issuer from SEC company facts |
| Bronze | `edgar_filing_text` | Risk Factors and MD&A text from the latest 10-K and 10-Q |
| Silver | `fred_daily` | one clean value per series per day |
| Silver | `issuer_facts` | deduplicated facts: latest filing per period, ranked tag choice |
| Silver | `filing_chunks` | ~2,000-character chunks with 200-character overlap, Change Data Feed on |
| Gold | `issuer_quarterly` | TTM revenue, EBITDA, interest, debt and ratios per issuer per quarter |
| Gold | `spread_signals` | daily segment spread, 20-day change, percentile, z-score, widening flag |
| Gold | `issuer_surveillance` (view) | latest quarter per issuer, 1-year changes (leverage, coverage, debt, EBITDA), watch reasons |
| Gold | `filing_chunks_index` | Delta Sync vector index with managed embeddings |

### Governed tools

Five Unity Catalog SQL table functions, read-only and parameterized, plus filtered vector
search. Their COMMENTs double as the tool descriptions the model reads.

| Tool | Source |
|---|---|
| `list_watchlist` | issuers flagged by at least one surveillance rule |
| `get_issuer_profile` | current metrics, 1-year changes, segment signal, watch reasons |
| `get_issuer_history` | quarterly trend |
| `get_segment_signal` | daily spread signal for one rating bucket |
| `get_market_rates` | 2, 5, 10-year Treasuries and the 10Y-2Y curve |
| `search_filings` | Vector Search over one issuer's filing chunks |

---

## Trust and evaluation

**Quote guardrail.** Models paraphrase. Before a note is returned, every quoted passage
is compared with its cited chunk in the silver table, after normalizing dashes, quotes
and spacing. A quote with any changed word is marked `[unverified quote]`, and a line
above the closing says how many failed. The web page highlights them in red.

**MLflow tracing.** Every run is traced in a Databricks MLflow experiment: each model
call, tool call, input, output and timing.

**Evals.** `src/agent/evaluate.py` runs a fixed question set (normal issuers, a bank, an
issuer without filing text, and a portfolio question) and scores each answer with
deterministic code checks against the gold tables:

| Scorer | gpt-oss-120b | Llama 3.3 70B |
|---|---|---|
| metrics_match (leverage, coverage) | **1.00** | 0.83 |
| debt_match (total debt) | **1.00** | 0.80 |
| quotes_grounded | 0.61 | **0.83** |
| sections, verdict, citations_valid, bank_caveat, watchlist_coverage, no_advice | 1.00 | 1.00 |

gpt-oss-120b is the default. It got every number right; its weaker quoting is caught by
the guardrail, while a wrong number cannot be caught after the fact.

---

## Interfaces

**Web app and API** (FastAPI, deployed on Render):

| Endpoint | Purpose |
|---|---|
| `GET /` | web page: watchlist, question box, rendered note |
| `GET /watchlist` | flagged issuers (no LLM) |
| `GET /issuers/{ticker}` | one issuer's profile (no LLM) |
| `POST /review` | run the agent; requires `X-Access-Code` when `ACCESS_CODE` is set |

**MCP server** (`src/mcp_server/server.py`): exposes the six data tools plus
`review_credit` to any MCP client, such as Claude Desktop.

---

## Running it

### Setup

```bash
conda create -n credit-surv python=3.12 -y
conda activate credit-surv
pip install -r requirements-dev.txt
cp .env.example .env     # then fill in your values
python scripts/check_connection.py
```

Requires a Databricks workspace (Free Edition works) with a SQL warehouse, a FRED API
key, and a SEC user agent string.

### Build the data (run in order)

```bash
python -m src.db                          # create the bronze, silver, gold schemas
python -m src.ingest.fred
python -m src.transform.silver_fred
python -m src.transform.gold_spreads
python -m src.ingest.edgar
python -m src.transform.silver_edgar
python -m src.transform.gold_issuers
python -m src.transform.gold_surveillance
python -m src.tools.uc_functions
python -m src.ingest.edgar_text
python -m src.transform.silver_chunks
python -m src.tools.vector_index
```

### Use it

```bash
python -m src.agent.tracing "Review PFE"        # one traced run in the terminal
python -m src.agent.evaluate                    # compare models
uvicorn src.api.main:app --reload               # web app at http://127.0.0.1:8000
python -m pytest -q tests                       # 22 offline tests
```

### Claude Desktop (MCP)

Add to `claude_desktop_config.json`, using your own paths:

```json
{
  "mcpServers": {
    "credit-surveillance": {
      "command": "C:\\path\\to\\envs\\credit-surv\\python.exe",
      "args": ["C:\\path\\to\\credit-surveillance-agent\\src\\mcp_server\\server.py"]
    }
  }
}
```

### Deploy (Render)

Build `pip install -r requirements.txt`; start
`uvicorn src.api.main:app --host 0.0.0.0 --port $PORT`; set `DATABRICKS_HOST`,
`DATABRICKS_TOKEN` (a dedicated, expiring token), `DATABRICKS_WAREHOUSE_ID`,
`ACCESS_CODE`, and `PYTHON_VERSION`.

---

## Project structure

```
src/
  config.py            settings, issuer universe, rating buckets, alert thresholds
  db.py                Databricks SQL Statement Execution helpers
  ingest/              FRED, EDGAR XBRL facts, EDGAR filing text  -> bronze
  transform/           silver and gold builds
  tools/               Unity Catalog functions, Vector Search index
  agent/               tools, LangGraph graph, guardrail, tracing, evals
  api/                 FastAPI service and web page
  mcp_server/          MCP server
tests/                 offline unit tests
scripts/               connection check, model listing, diagnostics
```

---

## Limitations

- **Coverage gaps from XBRL tagging.** Ford and GM report debt under custom
  captive-finance tags, so their leverage is blank. Interest expense is missing or
  net-only for AAPL, DAL, GM and M. EBIT uses a pretax-plus-interest fallback where
  operating income is not tagged (XOM, OXY, PFE).
- **Banks.** Debt/EBITDA and interest coverage are not meaningful for JPM, BAC, GS and
  WFC; the agent says so instead of interpreting them.
- **Filing text.** Section extraction misses INTC and WFC (nonstandard layouts, Exhibit
  13), JPM and BAC MD&A, and XOM's 10-K MD&A.
- **Spreads are segment-level.** Signals come from ICE BofA index spreads by rating
  bucket, not each issuer's own bonds. Rating buckets are approximate.
- **Signals use the full window.** Percentiles and z-scores are computed over the whole
  history, which suits surveillance but not backtesting.
- **Model behavior varies run to run,** even at temperature 0, which is why the evals
  and the guardrail exist.
- **Free tiers.** The Databricks warehouse and the Render instance sleep when idle, so
  the first request after a pause can take a few minutes.

## Future work

- Remote MCP on Render with OAuth, for claude.ai custom connectors
- Custom XBRL tags for captive-finance issuers, and Exhibit 13 for banks
- An LLM-as-judge scorer for reasoning quality, alongside the code-based checks
- Incremental chunk updates instead of a full rebuild

---

Built by Mohamed Desoky, Desoky Capital LLC. Data from SEC EDGAR and FRED (ICE BofA
indices). For research and demonstration only; not investment advice.
