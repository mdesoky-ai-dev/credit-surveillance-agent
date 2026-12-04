"""API: routing, input checks, and the access code, with the agent and tools stubbed."""

import json

import pytest
from fastapi.testclient import TestClient

from src.api import main


class FakeTool:
    def __init__(self, result):
        self.result = result

    def invoke(self, args):
        return json.dumps(self.result)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "list_watchlist", FakeTool([{"ticker": "PFE"}]))
    monkeypatch.setattr(main, "get_issuer_profile", FakeTool([{"ticker": "PFE"}]))
    monkeypatch.setattr(
        main, "traced_run",
        lambda q, model, verbose: '"quote" [PFE|x|mdna|0001] [unverified quote]\n'
        "Quote check: 1 of 1 quote(s) ... are marked [unverified quote].",
    )
    return TestClient(main.app)


def test_health_and_read_endpoints(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/watchlist").json() == [{"ticker": "PFE"}]
    assert client.get("/issuers/PFE").json() == {"ticker": "PFE"}


def test_tool_errors_become_400(client, monkeypatch):
    monkeypatch.setattr(main, "get_issuer_profile", FakeTool({"error": "Unknown ticker"}))
    assert client.get("/issuers/ZZZ").status_code == 400


def test_review_counts_only_tagged_quotes(client):
    body = client.post("/review", json={"question": "Review PFE"}).json()
    assert body["unverified_quotes"] == 1  # the caveat line's tag is not counted


def test_review_rejects_unknown_model_and_short_question(client):
    assert client.post("/review", json={"question": "Review PFE", "model": "gpt-9"}).status_code == 400
    assert client.post("/review", json={"question": "x"}).status_code == 422


def test_access_code_required_when_set(client, monkeypatch):
    monkeypatch.setenv("ACCESS_CODE", "secret")
    main.get_settings.cache_clear()
    review = {"question": "Review PFE"}
    assert client.post("/review", json=review).status_code == 401
    assert client.post("/review", json=review, headers={"X-Access-Code": "nope"}).status_code == 401
    assert client.post("/review", json=review, headers={"X-Access-Code": "secret"}).status_code == 200
