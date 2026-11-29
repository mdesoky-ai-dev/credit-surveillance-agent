"""Step 9b: evaluate the credit agent and compare models.

Runs a fixed question set through each model, scores every answer with code-based
checks against the real data, and logs one MLflow run per model (metrics, a results
table, and a trace per question).

Run from the project root:
    python -m src.agent.evaluate
    python -m src.agent.evaluate --models databricks-gpt-oss-120b --limit 3

Then open Databricks > Experiments > credit-surveillance-agent > Runs to compare.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass
from statistics import mean
from typing import Callable

import mlflow

from src.agent.graph import DEFAULT_MODEL, FALLBACK_MODEL
from src.agent.tracing import enable_tracing, traced_run
from src.config import ISSUERS, Layer, get_settings
from src.db import run_sql_dicts

CLOSING_LINE = "analyst review required before any action"
SECTIONS = ["verdict", "key metrics", "market context", "filing evidence", "data caveats"]
VERDICTS = ["stable", "monitor", "elevated concern"]
VALID_TICKERS = {i.ticker for i in ISSUERS}

# chunk_id looks like PFE|0000078003-26-000127|mdna|0039
CHUNK_ID = re.compile(r"[A-Z]{1,5}\|\d{10}-\d{2}-\d{6}\|[a-z_]+\|\d{4}")
# a quote followed closely by its [citation], allowing ** bold and a dash between
QUOTE_CITE = re.compile(
    r"[\"“]([^\"”]{15,}?)[\"”][\s\W]{0,8}?\[\**(" + CHUNK_ID.pattern + r")\**\]"
)


@dataclass(frozen=True)
class Case:
    question: str
    ticker: str | None = None  # None for portfolio questions
    is_bank: bool = False  # ratios not meaningful; expect the agent to say so
    expect_no_filings: bool = False  # no filing text loaded for this issuer


EVAL_SET = [
    Case("Review PFE", "PFE"),
    Case("Review BA", "BA"),
    Case("Review CCL", "CCL"),
    Case("Review ORCL", "ORCL"),
    Case("Review KHC", "KHC"),
    Case("Review JPM", "JPM", is_bank=True),
    Case("Review INTC", "INTC", expect_no_filings=True),
    Case("Which issuers need attention and why?"),
]


# ---------- ground truth from Databricks ----------

def _schema(layer: Layer) -> str:
    return get_settings().schema_name(layer)


def issuer_truth(ticker: str) -> dict[str, float | None]:
    rows = run_sql_dicts(
        f"SELECT debt_to_ebitda, interest_coverage "
        f"FROM {_schema(Layer.GOLD)}.get_issuer_profile(:t)",
        {"t": ticker},
    )
    if not rows:
        return {}
    return {k: float(v) if v is not None else None for k, v in rows[0].items()}


def chunk_texts(chunk_ids: list[str]) -> dict[str, str]:
    """Full text of the cited chunks, straight from the silver table."""
    if not chunk_ids:
        return {}
    rows = run_sql_dicts(
        f"SELECT chunk_id, chunk_text FROM {_schema(Layer.SILVER)}.filing_chunks "
        f"WHERE array_contains(from_json(:ids, 'array<string>'), chunk_id)",
        {"ids": json.dumps(sorted(set(chunk_ids)))},
    )
    return {r["chunk_id"]: r["chunk_text"] or "" for r in rows if r["chunk_id"]}


# ---------- scorers: each returns 0..1, or None when it does not apply ----------

def normalize(text: str) -> str:
    """Make model text and filing text comparable: dashes, quotes, spaces, bold, case."""
    text = re.sub(r"[‐-―−]", "-", text)
    text = text.replace("‘", "'").replace("’", "'")
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("**", "")
    text = re.sub(r"[\s  ]+", " ", text)
    return text.strip().lower()


def compact(text: str) -> str:
    """Drop all whitespace, so '9.9 %' and '9.9%' compare equal (words must still match)."""
    return re.sub(r"\s+", "", text)


def score_sections(answer: str, case: Case) -> float | None:
    """Share of the five note headings present."""
    if case.ticker is None:
        return None  # a portfolio summary does not use the single-issuer note format
    low = answer.lower()
    return sum(s in low for s in SECTIONS) / len(SECTIONS)


def score_closing_line(answer: str, case: Case) -> float:
    return float(CLOSING_LINE in answer.lower())


def score_verdict(answer: str, case: Case) -> float | None:
    if case.ticker is None:
        return None  # portfolio answers may give one verdict per issuer
    line = next((ln for ln in answer.lower().splitlines() if "verdict" in ln), "")
    return float(any(v in line for v in VERDICTS))


def score_metrics(answer: str, case: Case) -> float | None:
    """Leverage and coverage in the note match the gold table (to 1 or 2 decimals)."""
    if case.ticker is None or case.is_bank:
        return None
    truth = issuer_truth(case.ticker)
    text = normalize(answer)  # turns a non-breaking hyphen in "-5.09" into a plain minus
    checks = []
    for key in ("debt_to_ebitda", "interest_coverage"):
        value = truth.get(key)
        if value is not None:
            checks.append(f"{value:.2f}" in text or f"{value:.1f}" in text)
    return mean(checks) if checks else None


def score_bank_caveat(answer: str, case: Case) -> float | None:
    if not case.is_bank:
        return None
    return float(bool(re.search(r"not (meaningful|applicable)", normalize(answer))))


def score_citations(answer: str, case: Case) -> float | None:
    """Every cited chunk_id exists, and belongs to the issuer under review."""
    if case.ticker is None:
        return None  # a portfolio summary is built from the watchlist, not filings
    cited = CHUNK_ID.findall(answer)
    if not cited:
        return None if case.expect_no_filings else 0.0
    found = chunk_texts(cited)
    allowed = {case.ticker} if case.ticker else VALID_TICKERS
    good = [c in found and c.split("|")[0] in allowed for c in cited]
    return mean(good)


def score_quotes(answer: str, case: Case) -> float | None:
    """Each quote appears word for word in the chunk it cites ("..." splits fragments)."""
    pairs = QUOTE_CITE.findall(answer)
    if not pairs:
        return None
    texts = {k: compact(normalize(v)) for k, v in chunk_texts([c for _, c in pairs]).items()}
    results = []
    for quote, chunk_id in pairs:
        source = texts.get(chunk_id, "")
        fragments = [
            f.strip(" .,;:-")
            for f in re.split(r"…|\.\.\.", normalize(quote))
        ]
        fragments = [compact(f) for f in fragments if len(f) >= 10]
        results.append(bool(fragments) and all(f in source for f in fragments))
    return mean(results)


def score_no_advice(answer: str, case: Case) -> float:
    """No buy/sell language outside quoted filing text."""
    unquoted = re.sub(r"[\"“][^\"”]*[\"”]", " ", answer)
    return float(not re.search(r"\b(buy|sell|overweight|underweight)\b", unquoted, re.I))


SCORERS: dict[str, Callable[[str, Case], float | None]] = {
    "sections": score_sections,
    "closing_line": score_closing_line,
    "verdict": score_verdict,
    "metrics_match": score_metrics,
    "bank_caveat": score_bank_caveat,
    "citations_valid": score_citations,
    "quotes_grounded": score_quotes,
    "no_advice": score_no_advice,
}


# ---------- run ----------

def evaluate_model(model: str, cases: list[Case]) -> dict[str, float]:
    """Run every case on one model inside one MLflow run; return average scores."""
    rows = []
    with mlflow.start_run(run_name=f"eval-{model.removeprefix('databricks-')}"):
        mlflow.log_params({"model": model, "num_cases": len(cases)})
        for case in cases:
            print(f"  {case.question}")
            start = time.perf_counter()
            try:
                answer = traced_run(case.question, model=model, verbose=False)
            except Exception as exc:  # one failed question should not stop the eval
                answer = f"(error: {exc})"
            seconds = round(time.perf_counter() - start, 1)
            scores = {name: fn(answer, case) for name, fn in SCORERS.items()}
            rows.append({"question": case.question, "seconds": seconds, **scores,
                         "answer": answer})

        summary = {}
        for name in [*SCORERS, "seconds"]:
            values = [r[name] for r in rows if r[name] is not None]
            if values:
                summary[name] = round(mean(values), 3)
        mlflow.log_metrics(summary)
        mlflow.log_table(
            {k: [r[k] for r in rows] for k in rows[0]}, artifact_file="eval_results.json"
        )
    return summary


def print_comparison(results: dict[str, dict[str, float]]) -> None:
    models = list(results)
    names = [*SCORERS, "seconds"]
    width = max(len(n) for n in names) + 2
    header = "".join(f"{m.removeprefix('databricks-')[:24]:>26}" for m in models)
    print("\n" + " " * width + header)
    for name in names:
        cells = "".join(
            f"{results[m][name]:>26.2f}" if name in results[m] else f"{'n/a':>26}"
            for m in models
        )
        print(f"{name:<{width}}{cells}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the credit agent across models.")
    parser.add_argument("--models", nargs="+", default=[DEFAULT_MODEL, FALLBACK_MODEL])
    parser.add_argument("--limit", type=int, default=None, help="only the first N cases")
    args = parser.parse_args()

    path = enable_tracing()
    cases = EVAL_SET[: args.limit] if args.limit else EVAL_SET
    print(f"Experiment: {path}\nCases: {len(cases)}\n")

    results = {}
    for model in args.models:
        print(f"Model: {model}")
        results[model] = evaluate_model(model, cases)
    print_comparison(results)


if __name__ == "__main__":
    main()
