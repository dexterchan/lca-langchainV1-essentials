"""Label LangSmith traces so that the Lesson 1 agent and workflow can be compared.

Tracing turns on when LANGSMITH_TRACING=true and LANGSMITH_API_KEY are set,
in the environment or in python/.env. create_model() loads python/.env.

Each run gets:
    run_name  "<app>"                  for example "L1_fast_agent"
    tags      ["l1-compare", "<app>"]
    metadata  {"app": ..., "question": ..., "comparison_id": ...}

In LangSmith, filter by the tag "l1-compare". Then group by metadata "app"
to compare tokens, cost, latency, and the number of model calls.
"""

import os
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith.utils import tracing_is_enabled

COMPARISON_TAG = "l1-compare"

# One ID for each Python process. Set L1_COMPARISON_ID to share one ID
# between the agent run and the workflow run.
COMPARISON_ID = os.getenv(
    "L1_COMPARISON_ID", datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
)


def trace_config(app: str, question: str) -> dict[str, Any]:
    """Return a RunnableConfig that names, tags, and labels one traced run."""
    run_id = uuid4()
    print(f"Trace run ID: {run_id}")
    return {
        "run_id": run_id,
        "run_name": app,
        "tags": [COMPARISON_TAG, app],
        "metadata": {
            "app": app,
            "question": question,
            "comparison_id": COMPARISON_ID,
        },
    }


def report_tracing_status() -> None:
    """Print whether runs go to LangSmith, and to which project."""
    if tracing_is_enabled():
        project = os.getenv("LANGSMITH_PROJECT", "default")
        print(
            f"LangSmith tracing: ON. Project: {project}. Comparison ID: {COMPARISON_ID}"
        )
    else:
        print(
            "LangSmith tracing: OFF. Set LANGSMITH_TRACING=true and LANGSMITH_API_KEY."
        )


def flush_traces() -> None:
    """Wait until all traces are sent. Call this before the script ends."""
    wait_for_all_tracers()
