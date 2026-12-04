"""Shared test setup: dummy settings, so no test needs .env or a Databricks connection."""

import pytest

from src.config import get_settings


@pytest.fixture(autouse=True)
def dummy_settings(monkeypatch):
    monkeypatch.setenv("DATABRICKS_HOST", "https://example.cloud.databricks.com")
    monkeypatch.setenv("DATABRICKS_TOKEN", "dapi-test")
    monkeypatch.setenv("DATABRICKS_WAREHOUSE_ID", "test-warehouse")
    monkeypatch.delenv("ACCESS_CODE", raising=False)
    monkeypatch.chdir("/")  # keep a local .env from leaking into tests
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
