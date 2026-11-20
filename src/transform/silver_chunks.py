"""Step 7b: split bronze filing text into overlapping chunks for Vector Search.

One row per chunk in silver.filing_chunks. Change Data Feed is enabled so the
Vector Search index (step 7c) can stay in sync with this table automatically.

Run from the project root:
    python -m src.transform.silver_chunks
"""

from __future__ import annotations

import json
import re

from pydantic import BaseModel

from src.config import ISSUERS, Layer, get_settings
from src.db import run_sql

SOURCE_TABLE = "edgar_filing_text"
TARGET_TABLE = "filing_chunks"
TARGET_CHARS = 2_000  # about 400-500 words per chunk
OVERLAP_CHARS = 200  # repeat the end of each chunk at the start of the next
BATCH_SIZE = 200  # chunks per INSERT statement

ROW_SCHEMA = (
    "array<struct<chunk_id:string,ticker:string,form:string,section:string,accn:string,"
    "filing_date:string,report_date:string,chunk_index:int,chunk_text:string,"
    "char_count:int,source_url:string>>"
)

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


class Chunk(BaseModel):
    chunk_id: str
    ticker: str
    form: str
    section: str
    accn: str
    filing_date: str
    report_date: str
    chunk_index: int
    chunk_text: str
    char_count: int
    source_url: str


def _split_long(piece: str, limit: int) -> list[str]:
    """Cut an oversized piece (often a flattened table) at word boundaries."""
    words, parts, current = piece.split(" "), [], ""
    for word in words:
        if current and len(current) + 1 + len(word) > limit:
            parts.append(current)
            current = word
        else:
            current = f"{current} {word}" if current else word
    if current:
        parts.append(current)
    return parts


def chunk_text(text: str, target: int = TARGET_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    """Pack whole sentences into chunks of about `target` characters, with overlap."""
    sentences: list[str] = []
    for s in _SENTENCE_END.split(text):
        sentences.extend(_split_long(s, target) if len(s) > target else [s])

    chunks: list[str] = []
    current: list[str] = []
    for sentence in sentences:
        if current and len(" ".join(current)) + 1 + len(sentence) > target:
            finished = " ".join(current)
            chunks.append(finished)
            # Start the next chunk with the last ~overlap chars, from a word boundary
            tail = finished[-overlap:]
            current = [tail[tail.find(" ") + 1 :] if " " in tail else tail]
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks


def create_table(target: str) -> None:
    run_sql(f"""
        CREATE TABLE IF NOT EXISTS {target} (
            chunk_id     STRING NOT NULL,
            ticker       STRING NOT NULL,
            form         STRING NOT NULL,
            section      STRING NOT NULL,
            accn         STRING NOT NULL,
            filing_date  DATE,
            report_date  DATE,
            chunk_index  INT,
            chunk_text   STRING NOT NULL,
            char_count   INT,
            source_url   STRING
        )
        COMMENT 'Risk Factors and MD&A text split into ~2,000 character overlapping chunks for Vector Search'
        TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true')
    """)


def chunks_for_ticker(source: str, ticker: str) -> list[Chunk]:
    rows = run_sql(
        f"""
        SELECT accn, form, section, filing_date, report_date, source_url, text
        FROM {source}
        WHERE ticker = :ticker
        """,
        params={"ticker": ticker},
    )
    chunks: list[Chunk] = []
    for accn, form, section, filed, report, url, text in rows:
        for i, piece in enumerate(chunk_text(text or "")):
            chunks.append(
                Chunk(
                    chunk_id=f"{ticker}|{accn}|{section}|{i:04d}",
                    ticker=ticker, form=form, section=section, accn=accn,
                    filing_date=filed or "", report_date=report or "",
                    chunk_index=i, chunk_text=piece, char_count=len(piece),
                    source_url=url or "",
                )
            )
    return chunks


def insert(target: str, chunks: list[Chunk]) -> None:
    sql = f"""
        INSERT INTO {target}
        SELECT chunk_id, ticker, form, section, accn,
               to_date(nullif(filing_date, '')), to_date(nullif(report_date, '')),
               chunk_index, chunk_text, char_count, source_url
        FROM (SELECT inline(from_json(:payload, '{ROW_SCHEMA}')))
    """
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]
        run_sql(sql, params={"payload": json.dumps([c.model_dump() for c in batch])})


def main() -> None:
    s = get_settings()
    source = s.table_name(Layer.BRONZE, SOURCE_TABLE)
    target = s.table_name(Layer.SILVER, TARGET_TABLE)

    create_table(target)

    all_chunks: list[Chunk] = []
    for issuer in ISSUERS:
        chunks = chunks_for_ticker(source, issuer.ticker)
        all_chunks.extend(chunks)
        print(f"{issuer.ticker:<6} {len(chunks):>4} chunks")

    # Rebuild: clear, then insert, so the table always mirrors current bronze
    run_sql(f"DELETE FROM {target}")
    insert(target, all_chunks)

    summary = run_sql(f"""
        SELECT form, section, count(*) AS chunks, count(DISTINCT ticker) AS issuers,
               cast(avg(char_count) AS INT) AS avg_chars
        FROM {target}
        GROUP BY form, section
        ORDER BY form, section
    """)
    print("\nChunks by form and section")
    for form, section, n, issuers, avg_chars in summary:
        print(f"  {form:<5} {section:<13} {int(n):>5} chunks  {issuers:>3} issuers  "
              f"avg {int(avg_chars):,} chars")
    print(f"Total chunks: {len(all_chunks)}")


if __name__ == "__main__":
    main()
