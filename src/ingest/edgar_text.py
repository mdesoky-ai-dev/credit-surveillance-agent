"""Step 7a: pull Risk Factors and MD&A text from each issuer's latest 10-K and 10-Q.

Stores one row per (ticker, filing, section) in bronze, as plain text.

Run from the project root:
    python -m src.ingest.edgar_text
"""

from __future__ import annotations

import json
import re
import time
import warnings
from typing import Any, Final

import httpx
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from pydantic import BaseModel

from src.config import ISSUERS, Issuer, Layer, get_settings
from src.db import run_sql
from src.ingest.edgar import MAX_RETRIES, REQUEST_PAUSE, get_json, resolve_ciks

SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
DOC_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{accn_nodash}/{doc}"
TABLE = "edgar_filing_text"
MAX_SECTION_CHARS = 500_000  # anything longer means the end heading was missed

# Tags that start a new line on the page; headings live at the start of one
BLOCK_TAGS: Final[list[str]] = [
    "p", "div", "br", "tr", "li", "table", "section", "h1", "h2", "h3", "h4", "h5", "h6",
]

# Filings are XHTML (inline XBRL) with an XML header; the HTML parser handles them
# correctly, so this warning is expected and safe to silence.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

ROW_SCHEMA = (
    "array<struct<cik:string,ticker:string,accn:string,form:string,filing_date:string,"
    "report_date:string,section:string,text:string,char_count:int,source_url:string>>"
)

_ITEM = r"item\s*"
_SEP = r"\.?\s*[-:.–—]?\s*"
_MGMT = r"management.{0,3}s\s+discussion"

# (start heading, end heading, minimum length to accept) per form and section
SECTION_RULES: Final[dict[str, dict[str, tuple[str, str, int]]]] = {
    "10-K": {
        "risk_factors": (
            rf"{_ITEM}1a{_SEP}risk\s+factors",
            rf"{_ITEM}1b{_SEP}|{_ITEM}1c{_SEP}|{_ITEM}2{_SEP}properties",
            1_000,
        ),
        "mdna": (
            rf"{_ITEM}7{_SEP}{_MGMT}",
            rf"{_ITEM}7a{_SEP}|{_ITEM}8{_SEP}financial\s+statements",
            1_000,
        ),
    },
    "10-Q": {
        "mdna": (
            rf"{_ITEM}2{_SEP}{_MGMT}",
            rf"{_ITEM}3{_SEP}quantitative|{_ITEM}4{_SEP}controls",
            1_000,
        ),
        "risk_factors": (
            rf"{_ITEM}1a{_SEP}risk\s+factors",
            rf"{_ITEM}2{_SEP}unregistered|{_ITEM}3{_SEP}defaults|{_ITEM}5{_SEP}other"
            rf"|{_ITEM}6{_SEP}exhibits",
            50,  # 10-Q risk factors are often a short "no material changes" note
        ),
    },
}


class Filing(BaseModel):
    cik: str
    accn: str
    form: str
    filing_date: str
    report_date: str
    primary_doc: str


class FilingSection(BaseModel):
    cik: str
    ticker: str
    accn: str
    form: str
    filing_date: str
    report_date: str
    section: str
    text: str
    char_count: int
    source_url: str


def table_name() -> str:
    return get_settings().table_name(Layer.BRONZE, TABLE)


def create_table() -> None:
    run_sql(f"""
        CREATE TABLE IF NOT EXISTS {table_name()} (
            cik          STRING NOT NULL,
            ticker       STRING NOT NULL,
            accn         STRING NOT NULL,
            form         STRING NOT NULL,
            filing_date  STRING,
            report_date  STRING,
            section      STRING NOT NULL,
            text         STRING,
            char_count   INT,
            source_url   STRING,
            ingested_at  TIMESTAMP
        )
        COMMENT 'Risk Factors and MD&A text from each issuer latest 10-K and 10-Q, as plain text'
    """)


def get_text(client: httpx.Client, url: str) -> str:
    """Same retry pattern as get_json, but returns the raw document text."""
    for attempt in range(1, MAX_RETRIES + 1):
        time.sleep(REQUEST_PAUSE)
        try:
            resp = client.get(url)
        except httpx.TransportError:
            time.sleep(2**attempt)
            continue
        if resp.status_code == 429 or resp.status_code >= 500:
            time.sleep(2**attempt)
            continue
        if resp.status_code != 200:
            raise RuntimeError(f"SEC error {resp.status_code} for {url}")
        return resp.text
    raise RuntimeError(f"SEC failed after {MAX_RETRIES} attempts: {url}")


def latest_filings(client: httpx.Client, ciks: list[str]) -> dict[str, Filing]:
    """Most recent original 10-K and 10-Q across all of an issuer's CIKs."""
    best: dict[str, Filing] = {}
    for cik in ciks:
        recent: dict[str, Any] = get_json(client, SUBMISSIONS_URL.format(cik=cik))["filings"][
            "recent"
        ]
        for form, accn, filed, report, doc in zip(
            recent["form"],
            recent["accessionNumber"],
            recent["filingDate"],
            recent["reportDate"],
            recent["primaryDocument"],
        ):
            if form not in SECTION_RULES:
                continue
            if form not in best or filed > best[form].filing_date:
                best[form] = Filing(
                    cik=cik, accn=accn, form=form, filing_date=filed,
                    report_date=report, primary_doc=doc,
                )
    return best


def html_to_text(html: str) -> str:
    """Readable text with one line per block element (paragraph, div, table row).

    Keeping lines lets us tell a real heading (starts a line) from a cross-reference
    inside a sentence. Inline pieces are joined as written, so headings styled in
    small caps across several tags stay whole ("RISK", not "R ISK").
    """
    # Line breaks inside the HTML source are just formatting (a browser ignores them),
    # so drop them; the only line breaks we keep are the ones added at block tags.
    html = re.sub(r"[\r\n]+", " ", html)
    soup = BeautifulSoup(html, "lxml")
    for tag in soup.find_all(["script", "style", "ix:header"]):
        tag.decompose()  # ix:header holds hidden XBRL data, not readable text
    for tag in soup.find_all(BLOCK_TAGS):
        tag.insert_before("\n")
        tag.insert_after("\n")
    for cell in soup.find_all(["td", "th"]):
        cell.insert_after(" ")  # keep table cells on the same line, apart
    text = soup.get_text()
    text = text.replace("’", "'").replace("‘", "'").replace("\xa0", " ")
    text = re.sub(r"[^\S\n]+", " ", text)  # collapse spaces and tabs, keep line breaks
    text = re.sub(r"\s*\n\s*", "\n", text)  # trim each line, drop blank lines
    return text.strip()


def _line_start(pattern: str) -> re.Pattern[str]:
    """Match the pattern only at the start of a line (a heading, not a reference)."""
    return re.compile(rf"^[ \t]*(?:{pattern})", re.IGNORECASE | re.MULTILINE)


def extract_section(text: str, start_pat: str, end_pat: str, min_len: int) -> str | None:
    """Try every start heading and keep the longest section.

    Headings must start a line, which rules out cross-references such as
    "see Item 1A. Risk Factors of our 10-K". Table-of-contents entries produce tiny
    sections, so the longest match is the real one. Returns None if nothing
    plausible is found.
    """
    start_re = _line_start(start_pat)
    end_re = _line_start(end_pat)
    best: str | None = None
    for m in start_re.finditer(text):
        end = end_re.search(text, m.end())
        if not end:
            continue
        section = re.sub(r"\s+", " ", text[m.start() : end.start()]).strip()
        if len(section) > MAX_SECTION_CHARS:
            continue
        if best is None or len(section) > len(best):
            best = section
    return best if best and len(best) >= min_len else None


def upsert(row: FilingSection) -> None:
    run_sql(
        f"""
        MERGE INTO {table_name()} AS t
        USING (SELECT inline(from_json(:payload, '{ROW_SCHEMA}'))) AS s
        ON t.ticker = s.ticker AND t.accn = s.accn AND t.section = s.section
        WHEN MATCHED THEN UPDATE SET
            t.cik = s.cik, t.form = s.form, t.filing_date = s.filing_date,
            t.report_date = s.report_date, t.text = s.text, t.char_count = s.char_count,
            t.source_url = s.source_url, t.ingested_at = current_timestamp()
        WHEN NOT MATCHED THEN INSERT
            (cik, ticker, accn, form, filing_date, report_date, section, text,
             char_count, source_url, ingested_at)
        VALUES
            (s.cik, s.ticker, s.accn, s.form, s.filing_date, s.report_date, s.section,
             s.text, s.char_count, s.source_url, current_timestamp())
        """,
        params={"payload": json.dumps([row.model_dump()])},
    )


def process_issuer(client: httpx.Client, issuer: Issuer, cik: str) -> list[str]:
    """Fetch, extract and store sections for one issuer; return a status per filing."""
    ciks = [cik, *(c.zfill(10) for c in issuer.legacy_ciks)]
    status: list[str] = []
    for form, filing in sorted(latest_filings(client, ciks).items()):
        url = DOC_URL.format(
            cik_int=int(filing.cik),
            accn_nodash=filing.accn.replace("-", ""),
            doc=filing.primary_doc,
        )
        text = html_to_text(get_text(client, url))
        found: list[str] = []
        for section, (start_pat, end_pat, min_len) in SECTION_RULES[form].items():
            body = extract_section(text, start_pat, end_pat, min_len)
            if body is None:
                found.append(f"{section}=missing")
                continue
            upsert(
                FilingSection(
                    cik=filing.cik, ticker=issuer.ticker, accn=filing.accn, form=form,
                    filing_date=filing.filing_date, report_date=filing.report_date,
                    section=section, text=body, char_count=len(body), source_url=url,
                )
            )
            found.append(f"{section}={len(body):,}")
        status.append(f"{form} {filing.filing_date}: {', '.join(found)}")
    return status


def remove_stale_rows(run_start: str) -> int:
    """Delete rows this run did not refresh: superseded filings and sections no longer found.

    The table holds only each issuer's latest 10-K and 10-Q text, so anything older
    than this run is out of date (or was a bad extraction we have since fixed).
    """
    stale = run_sql(
        f"SELECT count(*) FROM {table_name()} WHERE ingested_at < cast(:run_start AS TIMESTAMP)",
        params={"run_start": run_start},
    )[0][0]
    run_sql(
        f"DELETE FROM {table_name()} WHERE ingested_at < cast(:run_start AS TIMESTAMP)",
        params={"run_start": run_start},
    )
    return int(stale or 0)


def main() -> None:
    create_table()
    headers = {"User-Agent": get_settings().sec_user_agent}
    # Use the warehouse clock, the same clock that stamps ingested_at in the MERGE
    run_start = run_sql("SELECT cast(current_timestamp() AS STRING)")[0][0]

    with httpx.Client(headers=headers, timeout=60, follow_redirects=True) as client:
        ciks = resolve_ciks(client)
        for issuer in ISSUERS:
            for line in process_issuer(client, issuer, ciks[issuer.ticker]):
                print(f"{issuer.ticker:<6} {line}")

    # Only after every issuer succeeded, so a failed run never deletes good rows
    print(f"\nRemoved {remove_stale_rows(run_start)} stale rows")

    summary = run_sql(f"""
        SELECT form, section, count(DISTINCT ticker) AS issuers,
               cast(avg(char_count) AS INT) AS avg_chars
        FROM {table_name()}
        GROUP BY form, section
        ORDER BY form, section
    """)
    print("\nCoverage")
    for form, section, issuers, avg_chars in summary:
        print(f"  {form:<5} {section:<13} {issuers:>3} issuers   avg {int(avg_chars):,} chars")


if __name__ == "__main__":
    main()
