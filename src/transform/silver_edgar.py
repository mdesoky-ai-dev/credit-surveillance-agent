"""Step 5b: clean bronze EDGAR facts into silver.issuer_facts.

One row per (ticker, metric, period). Run from the project root:
    python -m src.transform.silver_edgar
"""

from __future__ import annotations

import json
from typing import Final

from pydantic import BaseModel

from src.config import Layer, get_settings
from src.db import run_sql

SOURCE_TABLE = "edgar_facts_raw"
TARGET_TABLE = "issuer_facts"

MAP_SCHEMA = "array<struct<concept:string,metric:string,priority:int>>"


class ConceptMapping(BaseModel, frozen=True):
    concept: str  # us-gaap tag as reported
    metric: str  # our friendly name
    priority: int  # 1 = preferred when a company reports both tags for a period


# Only truly equivalent tags share a metric. Debt tags stay separate on purpose:
# they measure different things, and combining them is a gold-layer decision.
CONCEPT_MAP: Final[tuple[ConceptMapping, ...]] = (
    ConceptMapping(concept="Assets", metric="total_assets", priority=1),
    ConceptMapping(concept="Liabilities", metric="total_liabilities", priority=1),
    ConceptMapping(concept="StockholdersEquity", metric="equity", priority=1),
    ConceptMapping(concept="CashAndCashEquivalentsAtCarryingValue", metric="cash", priority=1),
    ConceptMapping(concept="LongTermDebt", metric="debt_long_term_total", priority=1),
    ConceptMapping(concept="LongTermDebtNoncurrent", metric="debt_long_term_noncurrent", priority=1),
    ConceptMapping(concept="LongTermDebtCurrent", metric="debt_long_term_current", priority=1),
    ConceptMapping(concept="DebtCurrent", metric="debt_current", priority=1),
    ConceptMapping(concept="Revenues", metric="revenue", priority=1),
    ConceptMapping(
        concept="RevenueFromContractWithCustomerExcludingAssessedTax",
        metric="revenue",
        priority=2,
    ),
    ConceptMapping(concept="OperatingIncomeLoss", metric="operating_income", priority=1),
    ConceptMapping(concept="NetIncomeLoss", metric="net_income", priority=1),
    ConceptMapping(concept="InterestExpense", metric="interest_expense", priority=1),
    ConceptMapping(concept="InterestExpenseNonoperating", metric="interest_expense", priority=2),
    ConceptMapping(
        concept="NetCashProvidedByUsedInOperatingActivities",
        metric="operating_cash_flow",
        priority=1,
    ),
    ConceptMapping(
        concept="DepreciationDepletionAndAmortization",
        metric="depreciation_amortization",
        priority=1,
    ),
    # Alternative debt tags: used only when the preferred tag is missing
    ConceptMapping(
        concept="LongTermDebtAndCapitalLeaseObligations",
        metric="debt_long_term_noncurrent",
        priority=2,
    ),
    ConceptMapping(
        concept="LongTermDebtAndCapitalLeaseObligationsCurrent",
        metric="debt_long_term_current",
        priority=2,
    ),
    ConceptMapping(
        concept="LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
        metric="debt_long_term_total",
        priority=2,
    ),
    ConceptMapping(concept="UnsecuredLongTermDebt", metric="debt_long_term_total", priority=3),
    # Notes-payable style tags (e.g., ORCL): last-resort alternatives
    ConceptMapping(concept="LongTermNotesPayable", metric="debt_long_term_noncurrent", priority=3),
    ConceptMapping(concept="LongTermNotesAndLoans", metric="debt_long_term_noncurrent", priority=4),
    ConceptMapping(concept="NotesPayableCurrent", metric="debt_long_term_current", priority=3),
    # The company's own all-in total debt, when it reports one
    ConceptMapping(
        concept="DebtLongtermAndShorttermCombinedAmount",
        metric="debt_total_reported",
        priority=1,
    ),
    ConceptMapping(
        concept="StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
        metric="equity",
        priority=2,
    ),
    # Separate metrics: may already be inside debt_current for some issuers,
    # so gold decides how to combine them (avoids double counting)
    ConceptMapping(
        concept="ShortTermBorrowings", metric="debt_short_term_borrowings", priority=1
    ),
    ConceptMapping(concept="CommercialPaper", metric="debt_commercial_paper", priority=1),
    # Lets gold derive liabilities = this - equity when Liabilities is missing
    ConceptMapping(
        concept="LiabilitiesAndStockholdersEquity",
        metric="total_liabilities_and_equity",
        priority=1,
    ),
    # Alternative interest and D&A tags: used only when the preferred tag is missing
    ConceptMapping(concept="InterestAndDebtExpense", metric="interest_expense", priority=3),
    ConceptMapping(concept="InterestExpenseDebt", metric="interest_expense", priority=4),
    ConceptMapping(
        concept="DepreciationAndAmortization", metric="depreciation_amortization", priority=2
    ),
    ConceptMapping(
        concept="DepreciationAmortizationAndAccretionNet",
        metric="depreciation_amortization",
        priority=3,
    ),
    # Separate pieces: gold adds them when no combined D&A figure exists
    ConceptMapping(concept="Depreciation", metric="depreciation", priority=1),
    ConceptMapping(
        concept="AmortizationOfIntangibleAssets", metric="amortization_intangibles", priority=1
    ),
    # Pre-tax income: gold builds operating income from it when that line is missing
    ConceptMapping(
        concept="IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        metric="pretax_income",
        priority=1,
    ),
)


def create_table(target: str) -> None:
    run_sql(f"""
        CREATE TABLE IF NOT EXISTS {target} (
            ticker             STRING NOT NULL,
            cik                STRING NOT NULL,
            metric             STRING NOT NULL,
            source_concept     STRING NOT NULL,
            period_type        STRING NOT NULL,
            period_start       DATE,
            period_end         DATE   NOT NULL,
            duration_days      INT,
            value              DOUBLE NOT NULL,
            form               STRING,
            filed              DATE,
            accn               STRING,
            bronze_ingested_at TIMESTAMP
        )
        COMMENT 'Issuer financial facts: mapped to metrics, typed, period-classified, one value per period'
    """)


def rebuild(source: str, target: str) -> None:
    run_sql(
        f"""
        INSERT OVERWRITE {target}
        WITH concept_map AS (
            SELECT inline(from_json(:concept_map, '{MAP_SCHEMA}'))
        ),
        typed AS (
            SELECT
                r.ticker,
                r.cik,
                m.metric,
                r.concept                     AS source_concept,
                m.priority,
                to_date(r.period_start)       AS period_start,
                to_date(r.period_end)         AS period_end,
                datediff(to_date(r.period_end), to_date(r.period_start)) AS duration_days,
                try_cast(r.value AS DOUBLE)   AS value,
                r.form,
                to_date(r.filed)              AS filed,
                r.accn,
                r.ingested_at
            FROM {source} AS r
            JOIN concept_map AS m ON r.concept = m.concept
            WHERE r.unit = 'USD'
              AND try_cast(r.value AS DOUBLE) IS NOT NULL
        ),
        classified AS (
            SELECT
                *,
                CASE
                    WHEN period_start IS NULL               THEN 'instant'
                    WHEN duration_days BETWEEN 80 AND 100   THEN 'quarter'
                    WHEN duration_days BETWEEN 350 AND 380  THEN 'annual'
                    ELSE 'ytd'
                END AS period_type
            FROM typed
        ),
        ranked AS (
            SELECT
                *,
                row_number() OVER (
                    PARTITION BY ticker, metric, period_start, period_end
                    ORDER BY priority, filed DESC, accn DESC
                ) AS rn
            FROM classified
        )
        SELECT
            ticker, cik, metric, source_concept, period_type,
            period_start, period_end, duration_days, value,
            form, filed, accn, ingested_at AS bronze_ingested_at
        FROM ranked
        WHERE rn = 1
        """,
        params={"concept_map": json.dumps([c.model_dump() for c in CONCEPT_MAP])},
    )


def main() -> None:
    s = get_settings()
    source = s.table_name(Layer.BRONZE, SOURCE_TABLE)
    target = s.table_name(Layer.SILVER, TARGET_TABLE)

    create_table(target)
    rebuild(source, target)

    bronze_rows = run_sql(f"SELECT count(*) FROM {source}")[0][0]
    summary = run_sql(f"""
        SELECT metric,
               count(DISTINCT ticker)                                  AS issuers,
               count_if(period_type = 'instant')                       AS instant,
               count_if(period_type = 'quarter')                       AS quarter,
               count_if(period_type = 'ytd')                           AS ytd,
               count_if(period_type = 'annual')                        AS annual
        FROM {target}
        GROUP BY metric
        ORDER BY issuers DESC, metric
    """)

    print(f"{'metric':<28}{'issuers':>8}{'instant':>9}{'quarter':>9}{'ytd':>6}{'annual':>8}")
    silver_rows = 0
    for metric, issuers, inst, qtr, ytd, ann in summary:
        silver_rows += sum(int(x or 0) for x in (inst, qtr, ytd, ann))
        print(f"{metric:<28}{issuers:>8}{inst:>9}{qtr:>9}{ytd:>6}{ann:>8}")
    print(f"Bronze rows: {bronze_rows}  |  Silver rows: {silver_rows}  "
          f"(duplicates across filings removed)")


if __name__ == "__main__":
    main()
