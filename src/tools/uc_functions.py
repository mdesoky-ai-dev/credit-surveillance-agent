"""Step 6: create Unity Catalog SQL functions that the agent calls as tools.

Each function is a fixed, read-only query over gold (or silver rates) with typed
inputs and outputs. The COMMENT text becomes the tool description the agent reads.

Run from the project root:
    python -m src.tools.uc_functions
"""

from __future__ import annotations

from src.config import Layer, get_settings
from src.db import run_sql


def function_sql(gold: str, silver: str) -> dict[str, str]:
    """CREATE statements keyed by function name. gold/silver are schema names."""
    return {
        "get_issuer_profile": f"""
            CREATE OR REPLACE FUNCTION {gold}.get_issuer_profile(
                ticker_symbol STRING COMMENT 'Issuer stock ticker, for example PFE or AAPL'
            )
            RETURNS TABLE (
                ticker STRING, sector STRING, rating_bucket STRING,
                financials_as_of DATE, financials_age_days INT,
                total_debt DOUBLE, total_debt_1y_ago DOUBLE, debt_change_pct_1y DOUBLE,
                ebitda_ttm DOUBLE, ebitda_ttm_1y_ago DOUBLE, ebitda_change_pct_1y DOUBLE,
                debt_method STRING, ebit_method STRING,
                debt_to_ebitda DOUBLE, debt_to_ebitda_1y_ago DOUBLE, leverage_change_1y DOUBLE,
                interest_coverage DOUBLE, interest_coverage_1y_ago DOUBLE,
                coverage_change_1y DOUBLE,
                debt_to_assets DOUBLE, cash_to_debt DOUBLE, cfo_to_debt DOUBLE,
                spread_as_of DATE, segment_spread_bps DOUBLE, segment_change_bps DOUBLE,
                segment_level_percentile DOUBLE, segment_change_zscore DOUBLE,
                segment_widening BOOLEAN, watch_reasons ARRAY<STRING>
            )
            COMMENT 'Current credit profile for one issuer: latest TTM leverage (debt/EBITDA) and EBIT interest coverage with 1-year changes, total debt and TTM EBITDA with their 1-year percent changes (which show whether leverage moved because of debt or earnings), debt and cash ratios, its rating segment latest spread signal, and rule-based watch reasons. Ratios for Financials sector issuers are not meaningful. Returns no rows for an unknown ticker.'
            RETURN
                SELECT ticker, sector, rating_bucket, financials_as_of, financials_age_days,
                       total_debt, total_debt_1y_ago, debt_change_pct_1y,
                       ebitda_ttm, ebitda_ttm_1y_ago, ebitda_change_pct_1y,
                       debt_method, ebit_method,
                       debt_to_ebitda, debt_to_ebitda_1y_ago, leverage_change_1y,
                       interest_coverage, interest_coverage_1y_ago, coverage_change_1y,
                       debt_to_assets, cash_to_debt, cfo_to_debt,
                       spread_as_of, segment_spread_bps, segment_change_bps,
                       segment_level_percentile, segment_change_zscore,
                       segment_widening, watch_reasons
                FROM {gold}.issuer_surveillance
                WHERE ticker = upper(ticker_symbol)
        """,
        "get_issuer_history": f"""
            CREATE OR REPLACE FUNCTION {gold}.get_issuer_history(
                ticker_symbol STRING COMMENT 'Issuer stock ticker, for example PFE or AAPL',
                num_quarters  INT    COMMENT 'How many of the most recent quarters to return, for example 8'
            )
            RETURNS TABLE (
                ticker STRING, period_end DATE,
                total_debt DOUBLE, debt_method STRING,
                revenue_ttm DOUBLE, ebitda_ttm DOUBLE, ebit_method STRING,
                debt_to_ebitda DOUBLE, interest_coverage DOUBLE,
                debt_to_assets DOUBLE, cash_to_debt DOUBLE, cfo_to_debt DOUBLE
            )
            COMMENT 'Quarterly history of one issuer credit metrics, most recent first: total debt, trailing-12-month revenue and EBITDA, leverage, EBIT interest coverage, and debt and cash ratios. Use it to judge whether credit quality is improving or deteriorating.'
            RETURN
                SELECT ticker, period_end, total_debt, debt_method,
                       revenue_ttm, ebitda_ttm, ebit_method,
                       debt_to_ebitda, interest_coverage,
                       debt_to_assets, cash_to_debt, cfo_to_debt
                FROM (
                    SELECT q.*,
                           row_number() OVER (ORDER BY period_end DESC) AS rn
                    FROM {gold}.issuer_quarterly AS q
                    WHERE q.ticker = upper(ticker_symbol)
                )
                WHERE rn <= num_quarters
                ORDER BY period_end DESC
        """,
        "get_segment_signal": f"""
            CREATE OR REPLACE FUNCTION {gold}.get_segment_signal(
                bucket_name STRING COMMENT 'Rating segment: IG, BBB, BB, HY, or CCC',
                num_days    INT    COMMENT 'How many of the most recent trading days to return; 1 gives only the latest'
            )
            RETURNS TABLE (
                bucket STRING, obs_date DATE, spread_bps DOUBLE, change_bps DOUBLE,
                threshold_bps DOUBLE, level_percentile DOUBLE, change_zscore DOUBLE,
                is_widening BOOLEAN, signal_reason STRING
            )
            COMMENT 'Daily ICE BofA option-adjusted spread signal for one rating segment, most recent first: spread level in basis points, 20-trading-day change, the segment widening threshold, level percentile within its 3-year range (0 tightest, 1 widest), z-score of the change, and the widening flag with its reason.'
            RETURN
                SELECT bucket, obs_date, spread_bps, change_bps, threshold_bps,
                       level_percentile, change_zscore, is_widening, signal_reason
                FROM (
                    SELECT s.*,
                           row_number() OVER (ORDER BY obs_date DESC) AS rn
                    FROM {gold}.spread_signals AS s
                    WHERE s.bucket = upper(bucket_name)
                )
                WHERE rn <= num_days
                ORDER BY obs_date DESC
        """,
        "get_market_rates": f"""
            CREATE OR REPLACE FUNCTION {gold}.get_market_rates(
                num_days INT COMMENT 'How many of the most recent trading days to return; 1 gives only the latest'
            )
            RETURNS TABLE (
                series_id STRING, label STRING, measure STRING,
                obs_date DATE, value_pct DOUBLE
            )
            COMMENT 'Recent US Treasury yields (2, 5 and 10 year) and the 10-year minus 2-year curve spread, in percent, most recent first. Higher yields raise refinancing costs for weaker issuers; a negative 10Y-2Y spread (inverted curve) is a classic recession warning.'
            RETURN
                SELECT series_id, label, measure, obs_date, value_pct
                FROM (
                    SELECT f.*,
                           row_number() OVER (PARTITION BY series_id ORDER BY obs_date DESC) AS rn
                    FROM {silver}.fred_daily AS f
                    WHERE f.measure IN ('treasury_yield', 'curve_spread')
                )
                WHERE rn <= num_days
                ORDER BY obs_date DESC, series_id
        """,
        "list_watchlist": f"""
            CREATE OR REPLACE FUNCTION {gold}.list_watchlist()
            RETURNS TABLE (
                ticker STRING, sector STRING, rating_bucket STRING,
                financials_as_of DATE, debt_to_ebitda DOUBLE, interest_coverage DOUBLE,
                segment_spread_bps DOUBLE, watch_reasons ARRAY<STRING>
            )
            COMMENT 'All issuers currently flagged by at least one surveillance rule, with their key ratios and watch reasons, most flagged first. Start here to decide which issuers need a closer look.'
            RETURN
                SELECT ticker, sector, rating_bucket, financials_as_of,
                       debt_to_ebitda, interest_coverage, segment_spread_bps, watch_reasons
                FROM {gold}.issuer_surveillance
                WHERE size(watch_reasons) > 0
                ORDER BY size(watch_reasons) DESC, ticker
        """,
    }


# One sample call per function, to confirm each works end to end
SMOKE_TESTS: dict[str, str] = {
    "get_issuer_profile": "get_issuer_profile('pfe')",
    "get_issuer_history": "get_issuer_history('PFE', 4)",
    "get_segment_signal": "get_segment_signal('bbb', 3)",
    "get_market_rates": "get_market_rates(1)",
    "list_watchlist": "list_watchlist()",
}


def main() -> None:
    s = get_settings()
    gold = s.schema_name(Layer.GOLD)
    silver = s.schema_name(Layer.SILVER)

    for name, sql in function_sql(gold, silver).items():
        run_sql(sql)
        print(f"Created {gold}.{name}")

    print("\nSmoke tests")
    for name, call in SMOKE_TESTS.items():
        rows = run_sql(f"SELECT * FROM {gold}.{call}")
        first = rows[0][:4] if rows else "(no rows)"
        print(f"  {call:<34} {len(rows):>3} rows   first: {first}")


if __name__ == "__main__":
    main()
