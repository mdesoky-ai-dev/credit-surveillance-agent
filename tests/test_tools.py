"""Agent tools: input validation and value cleanup, without touching Databricks."""

import json

from src.agent import tools
from src.agent.tools import _clean


def test_clean_restores_numbers_and_arrays():
    assert _clean("53.0") == 53
    assert _clean("4.65334") == 4.6533
    assert _clean("62671000000.0") == 62671000000
    assert _clean('["leverage_rising"]') == ["leverage_rising"]
    assert _clean("PFE") == "PFE"
    assert _clean(None) is None


def test_unknown_ticker_and_bucket_return_errors():
    assert "error" in json.loads(tools.get_issuer_profile.invoke({"ticker": "ZZZ"}))
    assert "error" in json.loads(tools.get_segment_signal.invoke({"bucket": "AAA"}))


def test_numeric_inputs_are_clamped(monkeypatch):
    sent = {}
    monkeypatch.setattr(tools, "run_sql_dicts", lambda sql, params: sent.update(params) or [])
    tools.get_issuer_history.invoke({"ticker": "PFE", "num_quarters": 500})
    assert sent["n"] == "12"
