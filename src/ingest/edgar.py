"""Step 4: pull selected XBRL financial facts from SEC EDGAR into bronze.

Run from the project root:
    python -m src.ingest.edgar
"""

from __future__ import annotations

import json
import time
from datetime import date, timedelta
from typing import Any, Final

import httpx
from pydantic import BaseModel

from src.config import ISSUERS, Issuer, Layer, get_settings
from src.db import run_sql

TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
TABLE = "edgar_facts_raw"
HISTORY_DAYS = 3 * 365
BATCH_SIZE = 1000
MAX_RETRIES = 3
REQUEST_PAUSE = 0.15  # SEC allows at most 10 requests per second
FORMS: Final[frozenset[str]] = frozenset({"10-K", "10-Q", "10-K/A", "10-Q/A"})

# Credit-relevant us-gaap concepts. Not every issuer reports every one
# (banks, for example, rarely report OperatingIncomeLoss); that's expected.
CONCEPTS: Final[tuple[str, ...]] = (
    "Assets",
    "Liabilities",
    "StockholdersEquity",
    "CashAndCashEquivalentsAtCarryingValue",
    "LongTermDebt",
    "LongTermDebtNoncurrent",
    "LongTermDebtCurrent",
    "DebtCurrent",
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "OperatingIncomeLoss",
    "NetIncomeLoss",
    "InterestExpense",
    "InterestExpenseNonoperating",
    "NetCashProvidedByUsedInOperatingActivities",
    "DepreciationDepletionAndAmortization",
    # Added for debt coverage: companies tag debt in many different ways
    "LongTermDebtAndCapitalLeaseObligations",
    "LongTermDebtAndCapitalLeaseObligationsCurrent",
    "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
    "ShortTermBorrowings",
    "CommercialPaper",
    "UnsecuredLongTermDebt",
    "LongTermNotesPayable",  # e.g., ORCL labels its debt as notes payable
    "LongTermNotesAndLoans",
    "NotesPayableCurrent",
    "DebtLongtermAndShorttermCombinedAmount",  # total debt as reported by the company
    # Added for ratio coverage (interest, D&A, and an EBIT fallback)
    "InterestAndDebtExpense",  # e.g., BA, OXY
    "InterestExpenseDebt",  # e.g., WMT
    "DepreciationAndAmortization",  # e.g., CCL, VZ
    "DepreciationAmortizationAndAccretionNet",  # e.g., WMT
    "Depreciation",  # e.g., INTC, MSFT, ORCL report D and A separately
    "AmortizationOfIntangibleAssets",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    # Added so gold can derive liabilities (= this - equity) for every issuer
    "LiabilitiesAndStockholdersEquity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
)

ROW_SCHEMA = (
    "array<struct<cik:string,ticker:string,concept:string,unit:string,"
    "period_start:string,period_end:string,value:string,fy:string,fp:string,"
    "form:string,filed:string,accn:string,frame:string>>"
)


class EdgarFact(BaseModel):
    cik: str
    ticker: str
    concept: str
    unit: str  # e.g. "USD"
    period_start: str | None  # present for flow items (revenue), absent for balances
    period_end: str
    value: str  # raw: stored as text, cast in silver
    fy: str | None  # fiscal year the filing belongs to
    fp: str | None  # fiscal period: FY, Q1, Q2, Q3
    form: str
    filed: str
    accn: str  # accession number: the filing's unique ID
    frame: str | None


def table_name() -> str:
    return get_settings().table_name(Layer.BRONZE, TABLE)


def create_table() -> None:
    run_sql(f"""
        CREATE TABLE IF NOT EXISTS {table_name()} (
            cik          STRING NOT NULL,
            ticker       STRING NOT NULL,
            concept      STRING NOT NULL,
            unit         STRING NOT NULL,
            period_start STRING,
            period_end   STRING NOT NULL,
            value        STRING,
            fy           STRING,
            fp           STRING,
            form         STRING,
            filed        STRING,
            accn         STRING NOT NULL,
            frame        STRING,
            ingested_at  TIMESTAMP
        )
        COMMENT 'Raw SEC XBRL company facts for selected credit concepts, as reported'
    """)


def get_json(client: httpx.Client, url: str) -> Any:
    for attempt in range(1, MAX_RETRIES + 1):
        time.sleep(REQUEST_PAUSE)
        resp = client.get(url)
        if resp.status_code == 429 or resp.status_code >= 500:
            time.sleep(2**attempt)
            continue
        if resp.status_code != 200:
            raise RuntimeError(f"SEC error {resp.status_code} for {url}")
        return resp.json()
    raise RuntimeError(f"SEC failed after {MAX_RETRIES} attempts: {url}")


def resolve_ciks(client: httpx.Client) -> dict[str, str]:
    """Map each configured ticker to its 10-digit, zero-padded CIK."""
    data = get_json(client, TICKER_MAP_URL)
    by_ticker = {
        row["ticker"].upper(): str(row["cik_str"]).zfill(10) for row in data.values()
    }
    missing = [i.ticker for i in ISSUERS if i.ticker not in by_ticker]
    if missing:
        raise RuntimeError(f"Tickers not found in SEC ticker map: {missing}")
    return {i.ticker: by_ticker[i.ticker] for i in ISSUERS}


def _opt(v: Any) -> str | None:
    return None if v is None else str(v)


def parse_facts(data: dict[str, Any], issuer: Issuer, cik: str, since: str) -> list[EdgarFact]:
    gaap = data.get("facts", {}).get("us-gaap", {})
    seen: set[tuple[str, str, str | None, str, str]] = set()
    facts: list[EdgarFact] = []

    for concept in CONCEPTS:
        for unit, entries in gaap.get(concept, {}).get("units", {}).items():
            for e in entries:
                if e.get("form") not in FORMS or e.get("filed", "") < since:
                    continue
                key = (concept, unit, e.get("start"), e["end"], e["accn"])
                if key in seen:  # MERGE fails if the batch holds duplicate keys
                    continue
                seen.add(key)
                facts.append(
                    EdgarFact(
                        cik=cik,
                        ticker=issuer.ticker,
                        concept=concept,
                        unit=unit,
                        period_start=e.get("start"),
                        period_end=e["end"],
                        value=str(e["val"]),
                        fy=_opt(e.get("fy")),
                        fp=_opt(e.get("fp")),
                        form=e["form"],
                        filed=e["filed"],
                        accn=e["accn"],
                        frame=_opt(e.get("frame")),
                    )
                )
    return facts


def upsert(rows: list[EdgarFact]) -> None:
    """Same pattern as FRED: insert new facts, update existing ones."""
    sql = f"""
        MERGE INTO {table_name()} AS t
        USING (SELECT inline(from_json(:payload, '{ROW_SCHEMA}'))) AS s
        ON  t.cik = s.cik
        AND t.concept = s.concept
        AND t.unit = s.unit
        AND t.period_start <=> s.period_start
        AND t.period_end = s.period_end
        AND t.accn = s.accn
        WHEN MATCHED THEN UPDATE SET
            t.ticker = s.ticker, t.value = s.value, t.fy = s.fy, t.fp = s.fp,
            t.form = s.form, t.filed = s.filed, t.frame = s.frame,
            t.ingested_at = current_timestamp()
        WHEN NOT MATCHED THEN INSERT
            (cik, ticker, concept, unit, period_start, period_end, value,
             fy, fp, form, filed, accn, frame, ingested_at)
        VALUES
            (s.cik, s.ticker, s.concept, s.unit, s.period_start, s.period_end,
             s.value, s.fy, s.fp, s.form, s.filed, s.accn, s.frame,
             current_timestamp())
    """
    for i in range(0, len(rows), BATCH_SIZE):
        batch = rows[i : i + BATCH_SIZE]
        payload = json.dumps([r.model_dump() for r in batch])
        run_sql(sql, params={"payload": payload})


def main() -> None:
    create_table()
    since = (date.today() - timedelta(days=HISTORY_DAYS)).isoformat()
    headers = {"User-Agent": get_settings().sec_user_agent}

    with httpx.Client(headers=headers, timeout=60) as client:
        ciks = resolve_ciks(client)
        for issuer in ISSUERS:
            # Current CIK first, then any older CIKs that hold this issuer's history
            legacy = tuple(c.zfill(10) for c in issuer.legacy_ciks)
            for cik in (ciks[issuer.ticker], *legacy):
                data = get_json(client, FACTS_URL.format(cik=cik))
                facts = parse_facts(data, issuer, cik, since)
                upsert(facts)
                concepts_found = len({f.concept for f in facts})
                tag = " (legacy)" if cik in legacy else ""
                print(f"{issuer.ticker:<6} CIK {cik}  {len(facts):>5} facts  "
                      f"{concepts_found:>2}/{len(CONCEPTS)} concepts{tag}")

    total = run_sql(f"SELECT count(*) FROM {table_name()}")
    print(f"Total rows in {table_name()}: {total[0][0]}")


if __name__ == "__main__":
    main()
