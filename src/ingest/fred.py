"""Step 3b: download FRED spread and Treasury series into bronze (raw, untouched).

Run from the project root:
    python -m src.ingest.fred
"""

from __future__ import annotations

import json
import time
from datetime import date, timedelta

import httpx
from pydantic import BaseModel

from src.config import SPREAD_SERIES, TREASURY_SERIES, Layer, get_settings
from src.db import run_sql

FRED_URL = "https://api.stlouisfed.org/fred/series/observations"
TABLE = "fred_raw"
HISTORY_DAYS = 3 * 365
BATCH_SIZE = 1000
MAX_RETRIES = 3

# Shape of each JSON row, so SQL can unpack the payload into columns
ROW_SCHEMA = (
    "array<struct<series_id:string,obs_date:string,value:string,"
    "realtime_start:string,realtime_end:string>>"
)


class FredObservation(BaseModel):
    series_id: str
    obs_date: str
    value: str  # raw: numbers as text, "." for missing
    realtime_start: str
    realtime_end: str


def table_name() -> str:
    return get_settings().table_name(Layer.BRONZE, TABLE)


def create_table() -> None:
    run_sql(f"""
        CREATE TABLE IF NOT EXISTS {table_name()} (
            series_id      STRING NOT NULL,
            obs_date       STRING NOT NULL,
            value          STRING,
            realtime_start STRING,
            realtime_end   STRING,
            ingested_at    TIMESTAMP
        )
        COMMENT 'Raw FRED observations, stored exactly as returned by the API'
    """)


def fetch_series(
    client: httpx.Client, series_id: str, start: date
) -> list[FredObservation]:
    params = {
        "series_id": series_id,
        "api_key": get_settings().fred_api_key.get_secret_value(),
        "file_type": "json",
        "observation_start": start.isoformat(),
    }
    for attempt in range(1, MAX_RETRIES + 1):
        resp = client.get(FRED_URL, params=params)

        if resp.status_code == 429 or resp.status_code >= 500:  # rate limit / outage
            time.sleep(2**attempt)
            continue
        if resp.status_code != 200:
            # Deliberately omit the URL: it contains the API key
            raise RuntimeError(
                f"FRED error {resp.status_code} for {series_id}: {resp.text[:200]}"
            )

        return [
            FredObservation(
                series_id=series_id,
                obs_date=o["date"],
                value=o["value"],
                realtime_start=o["realtime_start"],
                realtime_end=o["realtime_end"],
            )
            for o in resp.json()["observations"]
        ]

    raise RuntimeError(f"FRED failed after {MAX_RETRIES} attempts: {series_id}")


def upsert(rows: list[FredObservation]) -> None:
    """Insert new dates, update existing ones: safe to re-run any time."""
    sql = f"""
        MERGE INTO {table_name()} AS t
        USING (SELECT inline(from_json(:payload, '{ROW_SCHEMA}'))) AS s
        ON t.series_id = s.series_id AND t.obs_date = s.obs_date
        WHEN MATCHED THEN UPDATE SET
            t.value          = s.value,
            t.realtime_start = s.realtime_start,
            t.realtime_end   = s.realtime_end,
            t.ingested_at    = current_timestamp()
        WHEN NOT MATCHED THEN INSERT
            (series_id, obs_date, value, realtime_start, realtime_end, ingested_at)
        VALUES
            (s.series_id, s.obs_date, s.value, s.realtime_start, s.realtime_end,
             current_timestamp())
    """
    for i in range(0, len(rows), BATCH_SIZE):
        batch = rows[i : i + BATCH_SIZE]
        payload = json.dumps([r.model_dump() for r in batch])
        run_sql(sql, params={"payload": payload})


def main() -> None:
    create_table()
    start = date.today() - timedelta(days=HISTORY_DAYS)
    series_ids = [s.series_id for s in SPREAD_SERIES] + list(TREASURY_SERIES)

    with httpx.Client(timeout=30) as client:
        for sid in series_ids:
            rows = fetch_series(client, sid, start)
            upsert(rows)
            print(f"{sid:<14} {len(rows):>5} rows")

    total = run_sql(f"SELECT count(*) FROM {table_name()}")
    print(f"Total rows in {table_name()}: {total[0][0]}")


if __name__ == "__main__":
    main()
