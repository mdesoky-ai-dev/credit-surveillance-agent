"""Run SQL on the Databricks SQL warehouse via the Statement Execution API.

Run directly to create the bronze/silver/gold schemas:
    python -m src.db
"""

from __future__ import annotations

import time
from functools import lru_cache

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import (
    StatementParameterListItem,
    StatementResponse,
    StatementState,
)

from src.config import Layer, get_settings

POLL_SECONDS = 2
MAX_WAIT_SECONDS = 300  # generous: a stopped warehouse needs time to start

Row = list[str | None]  # the API returns every value as a string (or None)


class SqlError(RuntimeError):
    """Raised when a statement fails, is canceled, or times out."""


@lru_cache(maxsize=1)
def get_client() -> WorkspaceClient:
    s = get_settings()
    return WorkspaceClient(
        host=s.databricks_host, token=s.databricks_token.get_secret_value()
    )


def _state(resp: StatementResponse) -> StatementState | None:
    return resp.status.state if resp.status else None


def _execute(sql: str, params: dict[str, str | None] | None = None) -> StatementResponse:
    """Run one statement, wait for it to finish, and return the full response."""
    w = get_client()
    parameters = [
        StatementParameterListItem(name=k, value=v) for k, v in (params or {}).items()
    ]

    resp = w.statement_execution.execute_statement(
        statement=sql,
        warehouse_id=get_settings().databricks_warehouse_id,
        parameters=parameters or None,
        wait_timeout="30s",
    )

    deadline = time.monotonic() + MAX_WAIT_SECONDS
    while _state(resp) in (StatementState.PENDING, StatementState.RUNNING):
        if time.monotonic() > deadline:
            w.statement_execution.cancel_execution(resp.statement_id or "")
            raise SqlError(f"Timed out after {MAX_WAIT_SECONDS}s: {sql[:80]}")
        time.sleep(POLL_SECONDS)
        resp = w.statement_execution.get_statement(resp.statement_id or "")

    if _state(resp) != StatementState.SUCCEEDED:
        err = resp.status.error if resp.status else None
        message = err.message if err and err.message else "unknown error"
        raise SqlError(f"{_state(resp)}: {message}")

    return resp


def run_sql(sql: str, params: dict[str, str | None] | None = None) -> list[Row]:
    """Execute one statement and return its rows (empty list for DDL/DML).

    Use named markers for values, e.g. "SELECT * FROM t WHERE id = :id",
    with params={"id": "JPM"}. Never paste user/API data into SQL strings.
    """
    resp = _execute(sql, params)
    return resp.result.data_array or [] if resp.result else []


def run_sql_dicts(
    sql: str, params: dict[str, str | None] | None = None
) -> list[dict[str, str | None]]:
    """Like run_sql, but each row comes back as {column_name: value}."""
    resp = _execute(sql, params)
    columns = (
        resp.manifest.schema.columns
        if resp.manifest and resp.manifest.schema and resp.manifest.schema.columns
        else []
    )
    names = [c.name or f"col_{i}" for i, c in enumerate(columns)]
    rows = resp.result.data_array or [] if resp.result else []
    return [dict(zip(names, row)) for row in rows]


def ensure_schemas() -> list[str]:
    """Create workspace.credit_bronze / credit_silver / credit_gold if missing."""
    s = get_settings()
    created = []
    for layer in Layer:
        name = s.schema_name(layer)
        run_sql(f"CREATE SCHEMA IF NOT EXISTS {name}")
        created.append(name)
    return created


if __name__ == "__main__":
    for schema in ensure_schemas():
        print(f"Schema ready: {schema}")
    print(f"Warehouse check: {run_sql('SELECT current_catalog(), current_user()')}")
