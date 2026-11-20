"""Step 5d: build gold.spread_signals from silver.fred_daily.

One row per rating bucket per day: OAS level, change over the lookback window,
historical percentile, z-score of the change, and a widening flag.

Run from the project root:
    python -m src.transform.gold_spreads
"""

from __future__ import annotations

from src.config import ALERTS, Layer, get_settings
from src.db import run_sql

SOURCE_TABLE = "fred_daily"
TARGET_TABLE = "spread_signals"


def create_table(target: str) -> None:
    run_sql(f"""
        CREATE OR REPLACE TABLE {target} (
            bucket            STRING NOT NULL,
            series_id         STRING NOT NULL,
            label             STRING,
            obs_date          DATE   NOT NULL,
            spread_bps        DOUBLE NOT NULL,
            change_bps        DOUBLE,
            threshold_bps     DOUBLE,
            change_pct        DOUBLE,
            level_percentile  DOUBLE,
            change_zscore     DOUBLE,
            is_widening       BOOLEAN,
            signal_reason     STRING
        )
        COMMENT 'Daily credit-spread signals per rating bucket: level, change, percentile, z-score, widening flag'
    """)


def rebuild(source: str, target: str) -> None:
    # All values come from our own typed config, so inlining them is safe;
    # LAG's offset must be a literal, not a parameter marker.
    lookback = int(ALERTS.lookback_days)
    zscore = float(ALERTS.zscore)
    threshold_case = "CASE bucket " + " ".join(
        f"WHEN '{b}' THEN {float(v)}" for b, v in ALERTS.widening_bps.items()
    ) + " END"

    run_sql(f"""
        INSERT OVERWRITE {target}
        WITH spreads AS (
            SELECT bucket, series_id, label, obs_date, value_bps AS spread_bps
            FROM {source}
            WHERE measure = 'credit_spread'
        ),
        changes AS (
            SELECT
                *,
                spread_bps - lag(spread_bps, {lookback}) OVER w AS change_bps,
                {threshold_case} AS threshold_bps,
                try_divide(
                    spread_bps - lag(spread_bps, {lookback}) OVER w,
                    lag(spread_bps, {lookback}) OVER w
                ) AS change_pct,
                percent_rank() OVER (PARTITION BY bucket ORDER BY spread_bps)
                    AS level_percentile
            FROM spreads
            WINDOW w AS (PARTITION BY bucket ORDER BY obs_date)
        ),
        scored AS (
            SELECT
                *,
                try_divide(
                    change_bps - avg(change_bps) OVER (PARTITION BY bucket),
                    stddev(change_bps) OVER (PARTITION BY bucket)
                ) AS change_zscore
            FROM changes
        )
        SELECT
            bucket,
            series_id,
            label,
            obs_date,
            spread_bps,
            change_bps,
            threshold_bps,
            change_pct,
            level_percentile,
            change_zscore,
            coalesce(
                change_bps >= threshold_bps OR change_zscore >= {zscore},
                false
            ) AS is_widening,
            CASE
                WHEN change_bps >= threshold_bps AND change_zscore >= {zscore}
                    THEN 'absolute_and_zscore'
                WHEN change_bps >= threshold_bps THEN 'absolute'
                WHEN change_zscore >= {zscore}   THEN 'zscore'
            END AS signal_reason
        FROM scored
    """)


def _fmt(x: str | None, digits: int = 1, suffix: str = "") -> str:
    return f"{float(x):.{digits}f}{suffix}" if x is not None else "-"


def main() -> None:
    s = get_settings()
    source = s.table_name(Layer.SILVER, SOURCE_TABLE)
    target = s.table_name(Layer.GOLD, TARGET_TABLE)

    create_table(target)
    rebuild(source, target)

    latest = run_sql(f"""
        SELECT bucket, obs_date, spread_bps, change_bps, threshold_bps, level_percentile,
               change_zscore, is_widening
        FROM (
            SELECT *, row_number() OVER (PARTITION BY bucket ORDER BY obs_date DESC) AS rn
            FROM {target}
        )
        WHERE rn = 1
        ORDER BY spread_bps
    """)
    flagged = run_sql(f"""
        SELECT bucket,
               count_if(is_widening)                       AS days_flagged,
               count(*)                                    AS days
        FROM {target}
        GROUP BY bucket
        ORDER BY bucket
    """)

    print(f"Latest signal per bucket ({ALERTS.lookback_days}-day change)")
    print(f"{'bucket':<8}{'date':<12}{'OAS bps':>9}{'chg bps':>9}{'thresh':>8}"
          f"{'pctile':>8}{'z':>7}  widening")
    for bucket, d, lvl, chg, thr, pct, z, wid in latest:
        print(f"{bucket:<8}{d:<12}{_fmt(lvl, 0):>9}{_fmt(chg, 0):>9}{_fmt(thr, 0):>8}"
              f"{_fmt(pct, 2):>8}{_fmt(z, 2):>7}  {wid}")

    print("\nDays flagged as widening over the full history")
    for bucket, n_flagged, n_days in flagged:
        print(f"{bucket:<8}{n_flagged:>5} of {n_days} days")


if __name__ == "__main__":
    main()
