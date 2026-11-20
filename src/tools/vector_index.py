"""Step 7c: create (or refresh) the Vector Search index over filing chunks.

Databricks computes an embedding for each chunk with a hosted embedding model and
keeps the index in sync with silver.filing_chunks (via its Change Data Feed).

Run from the project root (first run can take 10-20 minutes):
    python -m src.tools.vector_index
"""

from __future__ import annotations

import json
import time
from typing import Final

from databricks.sdk.errors import NotFound
from databricks.sdk.service.vectorsearch import (
    DeltaSyncVectorIndexSpecRequest,
    EmbeddingSourceColumn,
    EndpointType,
    PipelineType,
    VectorIndexType,
)

from src.config import Layer, get_settings
from src.db import get_client

ENDPOINT_NAME = "credit-surveillance-search"
SOURCE_TABLE = "filing_chunks"
INDEX_NAME = "filing_chunks_index"

# First one the workspace actually serves wins (Free Edition limits some models)
EMBEDDING_CANDIDATES: Final[tuple[str, ...]] = (
    "databricks-qwen3-embedding-0-6b",
    "databricks-gte-large-en",
    "databricks-bge-large-en",
)

COLUMNS: Final[list[str]] = [
    "chunk_id", "ticker", "form", "section", "accn",
    "filing_date", "report_date", "chunk_index", "chunk_text", "source_url",
]

POLL_SECONDS = 30
ENDPOINT_TIMEOUT = 30 * 60
INDEX_TIMEOUT = 45 * 60


def pick_embedding_model() -> str:
    w = get_client()
    for name in EMBEDDING_CANDIDATES:
        try:
            w.serving_endpoints.get(name)
            return name
        except NotFound:
            continue
    raise RuntimeError(
        f"None of these embedding endpoints exist in this workspace: {EMBEDDING_CANDIDATES}. "
        "Check Serving in the Databricks sidebar for available embedding models."
    )


def ensure_endpoint() -> None:
    w = get_client()
    try:
        w.vector_search_endpoints.get_endpoint(ENDPOINT_NAME)
        print(f"Endpoint exists: {ENDPOINT_NAME}")
    except NotFound:
        print(f"Creating endpoint {ENDPOINT_NAME} (first time can take 5-15 minutes)...")
        w.vector_search_endpoints.create_endpoint(
            name=ENDPOINT_NAME, endpoint_type=EndpointType.STANDARD
        )

    deadline = time.monotonic() + ENDPOINT_TIMEOUT
    started = False
    while True:
        ep = w.vector_search_endpoints.get_endpoint(ENDPOINT_NAME)
        status = ep.endpoint_status
        state = status.state.value if status and status.state else "UNKNOWN"
        if state == "ONLINE":
            print("Endpoint is ONLINE")
            return
        if state == "STOPPED" and not started:  # idle endpoints can be stopped
            print("Endpoint is stopped; starting it")
            w.vector_search_endpoints.start_endpoint(ENDPOINT_NAME)
            started = True
        if state in ("OFFLINE", "RED_STATE", "DELETED"):
            raise RuntimeError(f"Endpoint state {state}: {status.message if status else ''}")
        if time.monotonic() > deadline:
            raise RuntimeError(f"Endpoint not online after {ENDPOINT_TIMEOUT // 60} minutes")
        print(f"  endpoint state: {state} ...")
        time.sleep(POLL_SECONDS)


def ensure_index(source: str, index: str, model: str) -> None:
    w = get_client()
    try:
        w.vector_search_indexes.get_index(index)
        print(f"Index exists: {index}; triggering a sync with the latest chunks")
        w.vector_search_indexes.sync_index(index)
    except NotFound:
        print(f"Creating index {index} with embedding model {model}")
        w.vector_search_indexes.create_index(
            name=index,
            endpoint_name=ENDPOINT_NAME,
            primary_key="chunk_id",
            index_type=VectorIndexType.DELTA_SYNC,
            delta_sync_index_spec=DeltaSyncVectorIndexSpecRequest(
                source_table=source,
                pipeline_type=PipelineType.TRIGGERED,  # sync when we ask, not continuously
                embedding_source_columns=[
                    EmbeddingSourceColumn(name="chunk_text", embedding_model_endpoint_name=model)
                ],
                columns_to_sync=COLUMNS,
            ),
        )


def wait_until_ready(index: str) -> None:
    w = get_client()
    deadline = time.monotonic() + INDEX_TIMEOUT
    while True:
        status = w.vector_search_indexes.get_index(index).status
        rows = status.indexed_row_count if status else None
        if status and status.ready:
            print(f"Index is ready: {rows} rows indexed")
            return
        if time.monotonic() > deadline:
            raise RuntimeError(f"Index not ready after {INDEX_TIMEOUT // 60} minutes")
        message = (status.message or "").strip()[:100] if status else ""
        print(f"  indexing... rows so far: {rows}  {message}")
        time.sleep(POLL_SECONDS)


def search(index: str, ticker: str, question: str, k: int = 3) -> list[dict[str, object]]:
    """Top-k chunks for one issuer, most similar to the question first."""
    w = get_client()
    resp = w.vector_search_indexes.query_index(
        index_name=index,
        columns=["ticker", "form", "section", "filing_date", "chunk_text"],
        query_text=question,
        num_results=k,
        filters_json=json.dumps({"ticker": ticker.upper()}),
    )
    names = [c.name for c in resp.manifest.columns] if resp.manifest and resp.manifest.columns else []
    rows = resp.result.data_array if resp.result and resp.result.data_array else []
    return [dict(zip(names, row)) for row in rows]


def main() -> None:
    s = get_settings()
    source = s.table_name(Layer.SILVER, SOURCE_TABLE)
    index = s.table_name(Layer.GOLD, INDEX_NAME)

    model = pick_embedding_model()
    print(f"Embedding model: {model}")
    ensure_endpoint()
    ensure_index(source, index, model)
    wait_until_ready(index)

    question = "patent expiration and loss of exclusivity"
    print(f"\nTest search: PFE, '{question}'")
    for hit in search(index, "PFE", question):
        text = str(hit.get("chunk_text", ""))[:160].replace("\n", " ")
        print(f"  [{hit.get('score')}] {hit.get('form')} {hit.get('section')}: {text}...")


if __name__ == "__main__":
    main()
