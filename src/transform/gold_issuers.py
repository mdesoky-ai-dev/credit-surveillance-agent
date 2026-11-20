"""Step 5c: build gold.issuer_quarterly from silver.issuer_facts.

One row per issuer per balance-sheet date: balance sheet, total debt,
trailing-12-month (TTM) flows, and credit ratios.

Run from the project root:
    python -m src.transform.gold_issuers
"""

from __future__ import annotations

import json

from src.config import ISSUERS, Layer, get_settings
from src.db import run_sql

SOURCE_TABLE = "issuer_facts"
TARGET_TABLE = "issuer_quarterly"

ISSUER_SCHEMA = "array<struct<ticker:string,sector:string,rating_bucket:string>>"

FLOW_METRICS = (
    "revenue",
    "operating_income",
    "net_income",
    "interest_expense",
    "operating_cash_flow",
    "depreciation_amortization",
    "depreciation",  # pieces, used when no combined D&A figure exists
    "amortization_intangibles",
    "pretax_income",  # used to build EBIT when operating income is missing
)


def create_table(target: str) -> None:
    run_sql(f"""
        CREATE OR REPLACE TABLE {target} (
            ticker                          STRING NOT NULL,
            sector                          STRING,
            rating_bucket                   STRING,
            period_end                      DATE   NOT NULL,
            total_assets                    DOUBLE,
            total_liabilities               DOUBLE,
            equity                          DOUBLE,
            cash                            DOUBLE,
            total_debt                      DOUBLE,
            debt_method                     STRING,
            revenue_ttm                     DOUBLE,
            operating_income_ttm            DOUBLE,
            pretax_income_ttm               DOUBLE,
            ebit_ttm                        DOUBLE,
            ebit_method                     STRING,
            net_income_ttm                  DOUBLE,
            interest_expense_ttm            DOUBLE,
            operating_cash_flow_ttm         DOUBLE,
            depreciation_amortization_ttm   DOUBLE,
            ebitda_ttm                      DOUBLE,
            debt_to_ebitda                  DOUBLE,
            interest_coverage               DOUBLE,
            debt_to_assets                  DOUBLE,
            liabilities_to_assets           DOUBLE,
            cash_to_debt                    DOUBLE,
            cfo_to_debt                     DOUBLE
        )
        COMMENT 'Issuer credit metrics per balance-sheet date: total debt, TTM flows, ratios'
    """)


def _pivot(metric: str, alias: str | None = None) -> str:
    return f"max(CASE WHEN metric = '{metric}' THEN value END) AS {alias or metric}"


def rebuild(source: str, target: str) -> None:
    flow_list = ", ".join(f"'{m}'" for m in FLOW_METRICS)
    ttm_pivot = ",\n            ".join(
        f"max(CASE WHEN metric = '{m}' THEN ttm_value END) AS {m}_ttm" for m in FLOW_METRICS
    )

    run_sql(
        f"""
        INSERT OVERWRITE {target}
        WITH issuers AS (
            SELECT inline(from_json(:issuers, '{ISSUER_SCHEMA}'))
        ),

        -- 1. Balance sheet: one row per issuer per balance-sheet date
        bs AS (
            SELECT
                ticker,
                period_end,
                {_pivot('total_assets')},
                {_pivot('total_liabilities')},
                {_pivot('total_liabilities_and_equity')},
                {_pivot('equity')},
                {_pivot('cash')},
                {_pivot('debt_total_reported')},
                {_pivot('debt_long_term_total')},
                {_pivot('debt_long_term_noncurrent')},
                {_pivot('debt_long_term_current')},
                {_pivot('debt_current')},
                {_pivot('debt_short_term_borrowings')},
                {_pivot('debt_commercial_paper')}
            FROM {source}
            WHERE period_type = 'instant'
            GROUP BY ticker, period_end
            HAVING max(CASE WHEN metric = 'total_assets' THEN value END) IS NOT NULL
        ),

        -- 2. Total debt: reported if available, otherwise constructed from pieces
        debt_parts AS (
            SELECT
                *,
                coalesce(
                    debt_long_term_noncurrent,
                    debt_long_term_total - coalesce(debt_long_term_current, 0)
                ) AS lt_noncurrent,
                coalesce(
                    debt_current,
                    coalesce(debt_long_term_current, 0)
                      + coalesce(debt_short_term_borrowings, 0)
                      + coalesce(debt_commercial_paper, 0)
                ) AS current_debt
            FROM bs
        ),
        debt AS (
            SELECT
                *,
                CASE
                    WHEN debt_total_reported IS NOT NULL THEN debt_total_reported
                    WHEN lt_noncurrent IS NOT NULL       THEN lt_noncurrent + current_debt
                END AS total_debt,
                CASE
                    WHEN debt_total_reported IS NOT NULL THEN 'reported'
                    WHEN lt_noncurrent IS NOT NULL       THEN 'constructed'
                END AS debt_method
            FROM debt_parts
        ),

        -- 3. TTM flows: YTD + last fiscal year - last year's same YTD
        flows AS (
            SELECT ticker, metric, period_start, period_end, duration_days, value
            FROM {source}
            WHERE period_type IN ('quarter', 'ytd', 'annual')
              AND metric IN ({flow_list})
        ),
        cum AS (  -- the longest (cumulative) figure ending on each date
            SELECT ticker, metric, period_start, period_end, duration_days, value
            FROM (
                SELECT f.*,
                       row_number() OVER (
                           PARTITION BY ticker, metric, period_end
                           ORDER BY duration_days DESC
                       ) AS rn
                FROM flows AS f
            )
            WHERE rn = 1
        ),
        ttm_long AS (
            SELECT
                c.ticker,
                c.metric,
                c.period_end,
                max(
                    CASE
                        WHEN c.duration_days >= 350 THEN c.value   -- fiscal year-end
                        ELSE c.value + a.value - p.value
                    END
                ) AS ttm_value
            FROM cum AS c
            LEFT JOIN flows AS a                         -- last full fiscal year
              ON  a.ticker = c.ticker
              AND a.metric = c.metric
              AND a.duration_days >= 350
              AND abs(datediff(c.period_start, date_add(a.period_end, 1))) <= 7
            LEFT JOIN flows AS p                         -- same YTD, one year earlier
              ON  p.ticker = c.ticker
              AND p.metric = c.metric
              AND abs(datediff(p.period_end, add_months(c.period_end, -12))) <= 7
              AND abs(p.duration_days - c.duration_days) <= 10
            GROUP BY c.ticker, c.metric, c.period_end
        ),
        ttm AS (
            SELECT
                ticker,
                period_end,
                {ttm_pivot}
            FROM ttm_long
            GROUP BY ticker, period_end
        ),

        -- 3b. Fill gaps: EBIT from pre-tax + interest; D&A from its pieces
        ttm_filled AS (
            SELECT
                *,
                coalesce(operating_income_ttm, pretax_income_ttm + interest_expense_ttm)
                    AS ebit_ttm,
                CASE
                    WHEN operating_income_ttm IS NOT NULL THEN 'operating_income'
                    WHEN pretax_income_ttm + interest_expense_ttm IS NOT NULL
                        THEN 'pretax_plus_interest'
                END AS ebit_method,
                coalesce(
                    depreciation_amortization_ttm,
                    depreciation_ttm + coalesce(amortization_intangibles_ttm, 0)
                ) AS dna_ttm
            FROM ttm
        )

        -- 4. Combine and compute ratios
        SELECT
            d.ticker,
            i.sector,
            i.rating_bucket,
            d.period_end,
            d.total_assets,
            coalesce(d.total_liabilities, d.total_liabilities_and_equity - d.equity)
                AS total_liabilities,
            d.equity,
            d.cash,
            d.total_debt,
            d.debt_method,
            t.revenue_ttm,
            t.operating_income_ttm,
            t.pretax_income_ttm,
            t.ebit_ttm,
            t.ebit_method,
            t.net_income_ttm,
            t.interest_expense_ttm,
            t.operating_cash_flow_ttm,
            t.dna_ttm                                                  AS depreciation_amortization_ttm,
            t.ebit_ttm + t.dna_ttm                                     AS ebitda_ttm,
            CASE
                WHEN t.ebit_ttm + t.dna_ttm > 0
                THEN try_divide(d.total_debt, t.ebit_ttm + t.dna_ttm)
            END AS debt_to_ebitda,
            try_divide(t.ebit_ttm, t.interest_expense_ttm)             AS interest_coverage,
            try_divide(d.total_debt, d.total_assets)                   AS debt_to_assets,
            try_divide(
                coalesce(d.total_liabilities, d.total_liabilities_and_equity - d.equity),
                d.total_assets
            )                                                          AS liabilities_to_assets,
            try_divide(d.cash, d.total_debt)                           AS cash_to_debt,
            try_divide(t.operating_cash_flow_ttm, d.total_debt)        AS cfo_to_debt
        FROM debt AS d
        JOIN issuers AS i ON d.ticker = i.ticker
        LEFT JOIN ttm_filled AS t ON d.ticker = t.ticker AND d.period_end = t.period_end
        """,
        params={
            "issuers": json.dumps(
                [i.model_dump(include={"ticker", "sector", "rating_bucket"}) for i in ISSUERS]
            )
        },
    )


def _fmt(x: str | None, suffix: str = "") -> str:
    return f"{float(x):.2f}{suffix}" if x is not None else "-"


def main() -> None:
    s = get_settings()
    source = s.table_name(Layer.SILVER, SOURCE_TABLE)
    target = s.table_name(Layer.GOLD, TARGET_TABLE)

    create_table(target)
    rebuild(source, target)

    latest = run_sql(f"""
        SELECT ticker, rating_bucket, period_end, debt_method,
               debt_to_ebitda, interest_coverage, debt_to_assets
        FROM (
            SELECT *, row_number() OVER (PARTITION BY ticker ORDER BY period_end DESC) AS rn
            FROM {target}
        )
        WHERE rn = 1
        ORDER BY rating_bucket, ticker
    """)
    total = run_sql(f"SELECT count(*), count(DISTINCT ticker) FROM {target}")[0]

    print("Latest balance-sheet date per issuer")
    print(f"{'ticker':<7}{'bucket':<7}{'period_end':<12}{'debt':<12}"
          f"{'debt/EBITDA':>12}{'int cover':>11}{'debt/assets':>13}")
    for ticker, bucket, period_end, method, lev, cov, dta in latest:
        print(f"{ticker:<7}{bucket:<7}{period_end:<12}{method or '-':<12}"
              f"{_fmt(lev, 'x'):>12}{_fmt(cov, 'x'):>11}{_fmt(dta):>13}")
    print(f"Gold rows: {total[0]}  |  Issuers: {total[1]}")


if __name__ == "__main__":
    main()
