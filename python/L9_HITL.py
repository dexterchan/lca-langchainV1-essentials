"""Interactive Python version of L9_HITL.ipynb.

Run the # %% cells in order in VS Code or Spyder.
See README.md for uv setup and terminal commands.
"""

# %% [markdown]
# # Middleware: Human In The Loop
# <img src="./assets/LC_HITL.png" width="300">
#

# %% [markdown]
# ## Setup

# %%
import sys
from pathlib import Path

# Find the lesson files from the script or the interactive working folder.
LESSON_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
if not (LESSON_DIR / "env_utils.py").is_file():
    LESSON_DIR = LESSON_DIR / "python"
if str(LESSON_DIR) not in sys.path:
    sys.path.insert(0, str(LESSON_DIR))

from llm import create_model
from env_utils import doublecheck_env
from tracing import flush_traces, report_tracing_status

llm = create_model()  # This also loads python/.env, including the LangSmith settings.

# Check and print results
doublecheck_env(str(LESSON_DIR / "example.env"))
report_tracing_status()

# %% [markdown]
# ## LangSmith tracing
# Tracing turns on when `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` are set.
# Set them in the environment or `python/.env`. `LANGSMITH_PROJECT` is optional.
#
# Each `invoke` call becomes one root trace. An interrupt ends the first trace.
# Each human decision then starts a new trace named `L9_HITL_resume`.
# The shared `thread_id` links these traces in the LangSmith Threads view.
# In LangSmith, filter by the tag `l9-hitl`.
# The metadata field `decision` shows `approve` or `reject` on resumed runs.

# %%
from uuid import uuid4

TRACE_NAME = "L9_HITL"
TRACE_TAG = "l9-hitl"


def trace_config(question: str, thread_id: str, decision: str | None = None) -> dict:
    """Return a RunnableConfig that labels one run. Pass `decision` when resuming."""
    run_id = uuid4()  # Each invoke needs its own run ID, even in the same thread.
    print(f"Trace run ID: {run_id}")
    metadata = {"app": TRACE_NAME, "question": question, "thread_id": thread_id}
    if decision is not None:
        metadata["decision"] = decision
    return {
        "configurable": {"thread_id": thread_id},
        "run_id": run_id,
        "run_name": TRACE_NAME if decision is None else f"{TRACE_NAME}_resume",
        "tags": [TRACE_TAG],
        "metadata": metadata,
    }


# %%
from sql_db import SQLDatabase

db = SQLDatabase.from_uri(f"sqlite:///{(LESSON_DIR / 'Chinook.db').as_posix()}")

# %%
from dataclasses import dataclass

@dataclass
class RuntimeContext:
    db: SQLDatabase

# %%
from langchain_core.tools import tool
from langgraph.runtime import get_runtime


@tool
def execute_sql(query: str) -> str:
    """Execute a SQLite command and return results."""
    runtime = get_runtime(RuntimeContext)
    db = runtime.context.db

    try:
        return db.run(query)
    except Exception as e:
        return f"Error: {e}"

# %%
SYSTEM_PROMPT = """You are a careful SQLite analyst.

Rules:
- Think step-by-step.
- When you need data, call the tool `execute_sql` with ONE SELECT query.
- Read-only only; no INSERT/UPDATE/DELETE/ALTER/DROP/CREATE/REPLACE/TRUNCATE.
- Limit to 5 rows unless the user explicitly asks otherwise.
- If the tool returns 'Error:', revise the SQL and try again.
- Prefer explicit column lists; avoid SELECT *.
- If the database is offline, ask user to try again later without further comment.
"""

# %% [markdown]
# ## Middleware

# %%
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model=llm,
    tools=[execute_sql],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=InMemorySaver(),
    context_schema=RuntimeContext,
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={"execute_sql": {"allowed_decisions": ["approve", "reject"]}},
        ),
    ],
)

# %%
from langgraph.types import Command

question = "What are the names of all the employees?"

# A unique ID keeps separate script runs apart in LangSmith.
thread_id = str(uuid4())

result = agent.invoke(
    {"messages": [{"role": "user", "content": question}]},
    config=trace_config(question, thread_id),
    context=RuntimeContext(db=db)
)

if "__interrupt__" in result:
    description = result['__interrupt__'][-1].value['action_requests'][-1]['description']
    print(f"\033[1;3;31m{80 * '-'}\033[0m")
    print(
        f"\033[1;3;31m Interrupt:{description}\033[0m"
    )

    result = agent.invoke(
        Command(
            resume={
                "decisions": [{"type": "reject", "message": "the database is offline."}]
            }
        ),
        config=trace_config(question, thread_id, decision="reject"),  # Same thread ID to resume the paused conversation
        context=RuntimeContext(db=db),
    )
    print(f"\033[1;3;31m{80 * '-'}\033[0m")

print(result["messages"][-1].content)

# %%
thread_id = str(uuid4())

result = agent.invoke(
    {"messages": [{"role": "user", "content": question}]},
    config=trace_config(question, thread_id),
    context=RuntimeContext(db=db)
)

while "__interrupt__" in result:
    description = result['__interrupt__'][-1].value['action_requests'][-1]['description']
    print(f"\033[1;3;31m{80 * '-'}\033[0m")
    print(
        f"\033[1;3;31m Interrupt:{description}\033[0m"
    )

    result = agent.invoke(
        Command(
            resume={"decisions": [{"type": "approve"}]}
        ),
        config=trace_config(question, thread_id, decision="approve"),  # Same thread ID to resume the paused conversation
        context=RuntimeContext(db=db),
    )

for msg in result["messages"]:
    msg.pretty_print()

# %%
# Send any waiting traces to LangSmith before the script ends.
flush_traces()
