"""Step 5a: clean bronze FRED data into silver.fred_daily.

Run from the project root:
    python -m src.transform.silver_fred
"""

from __future__ import annotations

import json
from typing import Final

from pydantic import BaseModel

from src.config import SPREAD_SERIES, TREASURY_SERIES, Layer, get_settings
from src.db import run_sql

SOURCE_TABLE = "fred_raw"
TARGET_TABLE = "fred_daily"

META_SCHEMA = (
    "array<struct<series_id:string,label:string,measure:string,bucket:string>>"
)

# Readable labels for the Treasury series (spread labels live in config)
TREASURY_LABELS: Final[dict[str, str]] = {
    "DGS2": "2-Year Treasury Yield",
    "DGS5": "5-Year Treasury Yield",
    "DGS10": "10-Year Treasury Yield",
    "T10Y2Y": "10Y minus 2Y Treasury Spread",
}


class SeriesMeta(BaseModel, frozen=True):
    series_id: str
    label: str
    measure: str  # credit_spread | treasury_yield | curve_spread
    bucket: str | None  # IG, BBB, HY, BB, CCC for credit spreads; else None


def build_series_meta() -> list[SeriesMeta]:
    meta = [
        SeriesMeta(
            series_id=s.series_id, label=s.label, measure="credit_spread", bucket=s.bucket
        )
        for s in SPREAD_SERIES
    ]
    for sid in TREASURY_SERIES:
        measure = "curve_spread" if sid == "T10Y2Y" else "treasury_yield"
        meta.append(
            SeriesMeta(
                series_id=sid,
                label=TREASURY_LABELS.get(sid, sid),
                measure=measure,
                bucket=None,
            )
        )
    return meta


def create_table(target: str) -> None:
    run_sql(f"""
        CREATE TABLE IF NOT EXISTS {target} (
            series_id          STRING NOT NULL,
            obs_date           DATE   NOT NULL,
            value_pct          DOUBLE NOT NULL,
            value_bps          DOUBLE NOT NULL,
            measure            STRING NOT NULL,
            bucket             STRING,
            label              STRING NOT NULL,
            bronze_ingested_at TIMESTAMP
        )
        COMMENT 'Daily FRED spreads and yields: typed, missing values removed, labeled'
    """)


def rebuild(source: str, target: str, meta: list[SeriesMeta]) -> None:
    """Replace the silver table's contents with a fresh clean copy of bronze."""
    run_sql(
        f"""
        INSERT OVERWRITE {target}
        WITH meta AS (
            SELECT inline(from_json(:series_meta, '{META_SCHEMA}'))
        )
        SELECT
            r.series_id,
            to_date(r.obs_date)                        AS obs_date,
            try_cast(r.value AS DOUBLE)                AS value_pct,
            round(try_cast(r.value AS DOUBLE) * 100, 2) AS value_bps,
            m.measure,
            m.bucket,
            m.label,
            r.ingested_at                              AS bronze_ingested_at
        FROM {source} AS r
        JOIN meta AS m ON r.series_id = m.series_id
        WHERE try_cast(r.value AS DOUBLE) IS NOT NULL
        """,
        params={"series_meta": json.dumps([m.model_dump() for m in meta])},
    )


def main() -> None:
    s = get_settings()
    source = s.table_name(Layer.BRONZE, SOURCE_TABLE)
    target = s.table_name(Layer.SILVER, TARGET_TABLE)

    create_table(target)
    rebuild(source, target, build_series_meta())

    bronze_rows = run_sql(f"SELECT count(*) FROM {source}")[0][0]
    summary = run_sql(f"""
        SELECT measure, count(DISTINCT series_id), count(*), min(obs_date), max(obs_date)
        FROM {target}
        GROUP BY measure
        ORDER BY measure
    """)

    print(f"{'measure':<16}{'series':>7}{'rows':>7}  first       last")
    silver_rows = 0
    for measure, n_series, n_rows, first, last in summary:
        silver_rows += int(n_rows or 0)
        print(f"{measure:<16}{n_series:>7}{n_rows:>7}  {first}  {last}")
    print(f"Bronze rows: {bronze_rows}  |  Silver rows: {silver_rows}  "
          f"|  Dropped (missing values): {int(bronze_rows or 0) - silver_rows}")


if __name__ == "__main__":
    main()
