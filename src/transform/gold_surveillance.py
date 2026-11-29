"""Step 5e: create the gold.issuer_surveillance view.

One row per issuer: latest credit metrics, year-over-year change (leverage,
coverage, and the debt and EBITDA changes that drive leverage), its rating
segment's latest spread signal, and rule-based watch reasons. A view, so it
always reflects the current gold tables with nothing to rebuild.

Run from the project root:
    python -m src.transform.gold_surveillance
"""

from __future__ import annotations

import json

from src.config import Layer, get_settings
from src.db import run_sql

ISSUERS_TABLE = "issuer_quarterly"
SPREADS_TABLE = "spread_signals"
TARGET_VIEW = "issuer_surveillance"

# Screening rules (candidates to move into config once tuned)
LEVERAGE_RISE_X = 0.5  # debt/EBITDA up at least this much year over year
WEAK_COVERAGE_X = 2.0  # EBIT / interest below this
COVERAGE_DROP_PCT = 0.30  # coverage down at least 30% year over year
WIDE_LEVEL_PCTILE = 0.90  # segment spread above this percentile of its range
PRIOR_YEAR_TOLERANCE_DAYS = 20  # match "one year ago" within this many days


def create_view(issuers: str, spreads: str, target: str) -> None:
    run_sql(f"""
        CREATE OR REPLACE VIEW {target}
        COMMENT 'One row per issuer: latest credit metrics, 1-year change, segment spread signal, watch reasons'
        AS
        WITH latest_issuer AS (
            SELECT * FROM (
                SELECT q.*,
                       row_number() OVER (PARTITION BY ticker ORDER BY period_end DESC) AS rn
                FROM {issuers} AS q
            )
            WHERE rn = 1
        ),
        prior_year AS (  -- the row closest to 12 months before the latest
            SELECT
                l.ticker,
                p.period_end        AS prior_period_end,
                p.total_debt        AS total_debt_1y_ago,
                p.ebitda_ttm        AS ebitda_ttm_1y_ago,
                p.debt_to_ebitda    AS debt_to_ebitda_1y_ago,
                p.interest_coverage AS interest_coverage_1y_ago,
                row_number() OVER (
                    PARTITION BY l.ticker
                    ORDER BY abs(datediff(p.period_end, add_months(l.period_end, -12)))
                ) AS rn
            FROM latest_issuer AS l
            JOIN {issuers} AS p
              ON  p.ticker = l.ticker
              AND abs(datediff(p.period_end, add_months(l.period_end, -12)))
                  <= {PRIOR_YEAR_TOLERANCE_DAYS}
        ),
        latest_spread AS (
            SELECT * FROM (
                SELECT s.*,
                       row_number() OVER (PARTITION BY bucket ORDER BY obs_date DESC) AS rn
                FROM {spreads} AS s
            )
            WHERE rn = 1
        ),
        joined AS (
            SELECT
                i.ticker,
                i.sector,
                i.rating_bucket,
                i.period_end                                  AS financials_as_of,
                datediff(current_date(), i.period_end)        AS financials_age_days,
                i.total_debt,
                py.total_debt_1y_ago,
                i.total_debt - py.total_debt_1y_ago           AS debt_change_1y,
                try_divide(i.total_debt - py.total_debt_1y_ago,
                           py.total_debt_1y_ago)              AS debt_change_pct_1y,
                i.debt_method,
                i.ebit_method,
                i.ebitda_ttm,
                py.ebitda_ttm_1y_ago,
                try_divide(i.ebitda_ttm - py.ebitda_ttm_1y_ago,
                           abs(py.ebitda_ttm_1y_ago))         AS ebitda_change_pct_1y,
                i.debt_to_ebitda,
                py.debt_to_ebitda_1y_ago,
                i.debt_to_ebitda - py.debt_to_ebitda_1y_ago   AS leverage_change_1y,
                i.interest_coverage,
                py.interest_coverage_1y_ago,
                i.interest_coverage - py.interest_coverage_1y_ago AS coverage_change_1y,
                i.debt_to_assets,
                i.cash_to_debt,
                i.cfo_to_debt,
                s.obs_date                                    AS spread_as_of,
                s.spread_bps                                  AS segment_spread_bps,
                s.change_bps                                  AS segment_change_bps,
                s.level_percentile                            AS segment_level_percentile,
                s.change_zscore                               AS segment_change_zscore,
                coalesce(s.is_widening, false)                AS segment_widening,
                i.sector <> 'Financials'                      AS ratios_apply
            FROM latest_issuer AS i
            LEFT JOIN prior_year AS py
              ON py.ticker = i.ticker AND py.rn = 1
            LEFT JOIN latest_spread AS s
              ON s.bucket = i.rating_bucket
        )
        SELECT
            *,
            filter(
                array(
                    CASE WHEN segment_widening THEN 'segment_spread_widening' END,
                    CASE WHEN segment_level_percentile >= {WIDE_LEVEL_PCTILE}
                         THEN 'segment_spread_at_3y_wide' END,
                    CASE WHEN ratios_apply AND leverage_change_1y >= {LEVERAGE_RISE_X}
                         THEN 'leverage_rising' END,
                    CASE WHEN ratios_apply AND interest_coverage < {WEAK_COVERAGE_X}
                         THEN 'interest_coverage_below_2x' END,
                    CASE WHEN ratios_apply AND interest_coverage_1y_ago > 0
                              AND try_divide(coverage_change_1y, interest_coverage_1y_ago)
                                  <= -{COVERAGE_DROP_PCT}
                         THEN 'coverage_falling' END,
                    CASE WHEN ratios_apply AND ebitda_ttm <= 0
                         THEN 'negative_ebitda' END
                ),
                x -> x IS NOT NULL
            ) AS watch_reasons
        FROM joined
    """)


def _fmt(x: str | None, suffix: str = "") -> str:
    return f"{float(x):.2f}{suffix}" if x is not None else "-"


def _pct(x: str | None) -> str:
    return f"{float(x):+.0%}" if x is not None else "-"


def main() -> None:
    s = get_settings()
    issuers = s.table_name(Layer.GOLD, ISSUERS_TABLE)
    spreads = s.table_name(Layer.GOLD, SPREADS_TABLE)
    target = s.table_name(Layer.GOLD, TARGET_VIEW)

    create_view(issuers, spreads, target)

    rows = run_sql(f"""
        SELECT ticker, rating_bucket, debt_to_ebitda, leverage_change_1y,
               debt_change_pct_1y, ebitda_change_pct_1y,
               interest_coverage, coverage_change_1y, segment_spread_bps, watch_reasons
        FROM {target}
        ORDER BY size(watch_reasons) DESC, rating_bucket, ticker
    """)

    print(f"{'ticker':<7}{'bucket':<7}{'debt/EBITDA':>12}{'chg 1y':>9}{'debt %':>9}"
          f"{'EBITDA %':>10}{'int cover':>11}{'chg 1y':>9}{'seg bps':>9}  watch reasons")
    on_watch = 0
    for ticker, bucket, lev, dlev, ddebt, debitda, cov, dcov, seg, reasons_json in rows:
        reasons = json.loads(reasons_json) if reasons_json else []
        on_watch += bool(reasons)
        print(f"{ticker:<7}{bucket:<7}{_fmt(lev, 'x'):>12}{_fmt(dlev, 'x'):>9}"
              f"{_pct(ddebt):>9}{_pct(debitda):>10}"
              f"{_fmt(cov, 'x'):>11}{_fmt(dcov, 'x'):>9}{_fmt(seg):>9}  "
              f"{', '.join(reasons) or '-'}")
    print(f"\nIssuers with at least one watch reason: {on_watch} of {len(rows)}")


if __name__ == "__main__":
    main()
