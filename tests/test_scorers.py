"""Eval scorers: deterministic checks of the agent's credit notes."""

from src.agent import evaluate as ev
from src.agent.evaluate import Case

PFE = Case("Review PFE", "PFE")
PORTFOLIO = Case("Which issuers need attention and why?")


def test_money_amounts_reads_units_and_precision():
    amounts = dict(ev.money_amounts("$62.7 bn, $1,250 million, and 18003000000"))
    assert amounts[62.7e9] == 0.05e9
    assert amounts[1.25e9] == 0.5e6
    assert amounts[18003000000.0] == 1.0


def test_score_debt_accepts_rounding_and_catches_wrong_figures(monkeypatch):
    monkeypatch.setattr(ev, "issuer_truth", lambda t: {"total_debt": 62_671_000_000.0})
    assert ev.score_debt("- Total debt: $62.7 bn (+1.55%)", PFE) == 1.0
    assert ev.score_debt("Total debt: $62.67 billion", PFE) == 1.0
    assert ev.score_debt("Total debt: $62,711,000,000", PFE) == 0.0
    assert ev.score_debt("No amounts here", PFE) is None


def test_score_metrics_handles_special_minus_signs(monkeypatch):
    monkeypatch.setattr(
        ev, "issuer_truth", lambda t: {"debt_to_ebitda": None, "interest_coverage": -5.0949}
    )
    assert ev.score_metrics("Interest coverage: ‑5.09×", Case("Review KHC", "KHC")) == 1.0


def test_score_watchlist_counts_named_tickers(monkeypatch):
    monkeypatch.setattr(ev, "watchlist_truth", lambda: ["KHC", "PFE", "F", "INTC", "T"])
    assert ev.score_watchlist("KHC, PFE, F, INTC and T are flagged.", PORTFOLIO) == 1.0
    assert ev.score_watchlist("KHC has negative EBITDA.", PORTFOLIO) == 0.2
    assert ev.score_watchlist("anything", PFE) is None  # single-issuer question


def test_format_scorers():
    note = (
        "Verdict: Monitor - leverage rose.\nKey metrics\nMarket context\n"
        "Filing evidence\nData caveats\nAnalyst review required before any action."
    )
    assert ev.score_sections(note, PFE) == 1.0
    assert ev.score_closing_line(note, PFE) == 1.0
    assert ev.score_verdict(note, PFE) == 1.0
    assert ev.score_verdict("Verdict: risky", PFE) == 0.0
    assert ev.score_no_advice(note, PFE) == 1.0
    assert ev.score_no_advice("Investors should sell the bonds.", PFE) == 0.0
    assert ev.score_no_advice('"We may sell assets" [x]', PFE) == 1.0  # quoted filing text
