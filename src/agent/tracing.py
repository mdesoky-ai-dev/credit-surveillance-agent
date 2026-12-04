"""Step 9a: MLflow tracing for the credit agent.

Every run is recorded as a trace in a Databricks MLflow experiment: each model call,
each tool call, their inputs and outputs, and how long each took.

Run from the project root:
    python -m src.agent.tracing "Review PFE"
    python -m src.agent.tracing "Review PFE" --model databricks-meta-llama-3-3-70b-instruct

Then open Databricks > Experiments > credit-surveillance-agent > Traces.
"""

from __future__ import annotations

import argparse
import os
import sys
from functools import lru_cache

import mlflow

from src.agent.graph import DEFAULT_MODEL, run
from src.config import get_settings
from src.db import get_client

EXPERIMENT_NAME = "credit-surveillance-agent"


@lru_cache(maxsize=1)
def enable_tracing() -> str | None:
    """Point MLflow at the Databricks workspace and turn on LangChain autologging.

    Runs once per process; later calls return the cached experiment path. Returns None
    if tracing cannot be set up, so the agent still runs (just untraced).
    """
    s = get_settings()
    # MLflow reads credentials from environment variables, not from our .env loader.
    os.environ.setdefault("DATABRICKS_HOST", s.databricks_host)
    os.environ.setdefault("DATABRICKS_TOKEN", s.databricks_token.get_secret_value())

    try:
        mlflow.set_tracking_uri("databricks")
        path = s.credit_experiment
        if not path:
            user = get_client().current_user.me().user_name
            path = f"/Users/{user}/{EXPERIMENT_NAME}"
        mlflow.set_experiment(path)
        mlflow.langchain.autolog()  # traces every LangChain / LangGraph call automatically
    except Exception as exc:  # tracing is useful but must never take the agent down
        print(f"MLflow tracing disabled: {exc}", file=sys.stderr)  # stdout may carry MCP
        return None
    return path


def traced_run(question: str, model: str = DEFAULT_MODEL, verbose: bool = True) -> str:
    """Run the agent inside one named trace, tagged with the model."""
    if enable_tracing() is None:
        return run(question, model=model, verbose=verbose)
    with mlflow.start_span(name="credit_review") as span:
        span.set_inputs({"question": question, "model": model})
        answer = run(question, model=model, verbose=verbose)
        span.set_outputs({"answer": answer})
        mlflow.update_current_trace(tags={"model": model})
    return answer


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the credit agent with MLflow tracing.")
    parser.add_argument("question")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    path = enable_tracing()
    print(f"Experiment: {path}\nModel: {args.model}\nQuestion: {args.question}\n\nTool calls:")
    answer = traced_run(args.question, model=args.model)
    print("\n" + "=" * 80 + "\n" + answer)
    print(f"\nTrace saved. Open Experiments > {EXPERIMENT_NAME} > Traces in Databricks.")


if __name__ == "__main__":
    main()
