"""Provide small model tasks and code-enforced controls for fixed workflows.

Layout of this file:
    1. Settings
    2. Helpers that read model output
    3. Graph state and context
    4. Output type of each node
    5. Read-only SQLite access
    6. The graph nodes (class SQLNodes)
"""

import json
import re
import sqlite3
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime
from langgraph.types import Overwrite

from sql_db import SQLDatabase

# ---------------------------------------------------------------------------
# 1. Settings
# ---------------------------------------------------------------------------

PUBLIC_TABLES = {"Album", "Artist", "Genre", "Playlist", "PlaylistTrack", "Track"}
MAX_ROWS = 5  # Default row limit for read_query.
MAX_QUERY_CHARS = 4096
MAX_TEXT_CHARS = 300  # Long text values in a row are cut to this length.
HISTORY_MESSAGES = 6  # Earlier messages sent to the model with a new question.

# One database row, for example ("Rock", 1297).
Row = tuple[Any, ...]

# The three routes that SQLNodes.route can return.
Route = Literal["ready", "retry", "stop"]

GENERATE_SQL_PROMPT = " ".join(
    [
        "Return exactly one SQLite SELECT or read-only WITH query.",
        "Return SQL only. Do not request tools or choose workflow steps.",
        "Use only the supplied schema. Prefer explicit columns.",
        "At most {max_rows} rows are returned.",
        "For a question that asks for the top, most, least, or 'which' item,",
        "do not use LIMIT 1. Sort the rows and use LIMIT 5,",
        "so the answer can show the leader and the next items.",
    ]
)

SUMMARIZE_PROMPT = " ".join(
    [
        "Answer the question using only the supplied SQL results.",
        "If truncated is true, more rows exist than shown.",
        "Then say that the list is partial and do not call it complete.",
        "Start with the direct answer.",
        "If there are several ranked rows, then show them in a small Markdown table.",
        "Make numbers easy to read: use thousands separators,",
        "round to at most two decimals, and add a converted unit when it helps,",
        "for example milliseconds as minutes. Keep the original unit as well.",
        "Do not request tools or propose workflow steps.",
    ]
)


# ---------------------------------------------------------------------------
# 2. Helpers that read model output
# ---------------------------------------------------------------------------


def plain_content(message: BaseMessage) -> str:
    """Return the text of a model reply, and reject tool requests or empty text."""
    if isinstance(message, AIMessage) and message.tool_calls:
        raise ValueError("The model must return data, not tool requests.")
    if not isinstance(message.content, str) or not message.content.strip():
        raise ValueError("The model returned no text.")
    return message.content.strip()


def unfence(text: str) -> str:
    """Remove one surrounding Markdown code fence, such as ```sql ... ```."""
    match = re.fullmatch(r"```(?:sql|json)?\s*\n(.*?)\n```", text.strip(), re.DOTALL)
    return match.group(1).strip() if match else text.strip()


# ---------------------------------------------------------------------------
# 3. Graph state and context
# ---------------------------------------------------------------------------


@dataclass
class SQLContext:
    """Trusted values that the caller supplies for each run."""

    db: SQLDatabase
    is_employee: bool = True


class SQLState(TypedDict, total=False):
    """Shared fields that the nodes read and write."""

    question: str  # Input from the caller.
    schema: str  # Written by prepare.
    sql: str  # Written by generate_sql.
    attempts: int  # Written by generate_sql.
    columns: list[str]  # Written by execute_sql.
    rows: list[Row]  # Written by execute_sql.
    truncated: bool  # Written by execute_sql. True if more rows exist.
    error: str  # Written by most nodes. Empty means no error.
    answer: str  # Written by summarize or stop.
    approval: str
    history: Annotated[list[BaseMessage], add_messages]


# ---------------------------------------------------------------------------
# 4. Output type of each node
#
# Each node returns only the fields that it changes.
# LangGraph merges that dictionary into SQLState.
# ---------------------------------------------------------------------------


class PrepareOutput(TypedDict, total=False):
    schema: str
    sql: str
    rows: list[Row]
    columns: list[str]
    truncated: bool
    answer: str
    error: str
    attempts: int
    approval: str
    history: Overwrite  # Present only for public users. Clears the history.


class GenerateSQLOutput(TypedDict):
    sql: str
    error: str
    attempts: int


class ValidateSQLOutput(TypedDict):
    error: str


class ExecuteSQLOutput(TypedDict):
    columns: list[str]
    rows: list[Row]
    truncated: bool
    error: str


class SummarizeOutput(TypedDict):
    answer: str
    error: str
    history: list[BaseMessage]


class StopOutput(TypedDict):
    answer: str


# ---------------------------------------------------------------------------
# 5. Read-only SQLite access
# ---------------------------------------------------------------------------


@contextmanager
def read_connection(
    db: SQLDatabase,
    allowed_tables: Collection[str] | None = None,
) -> Iterator[sqlite3.Connection]:
    """Open SQLite in read-only mode and enforce the permitted operations."""
    database = db._engine.url.database
    if not database:
        raise ValueError(
            "The workflow needs a SQLite database file, not an in-memory database."
        )
    path = Path(database).resolve()
    connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    allowed = (
        {name.casefold() for name in allowed_tables}
        if allowed_tables is not None
        else None
    )

    def authorize(
        action: int,
        name: str | None,
        detail: str | None,
        database: str | None,
        source: str | None,
    ) -> int:
        """Allow reads of permitted tables. Deny every other action."""
        if action == sqlite3.SQLITE_READ:
            if allowed is not None and (name or "").casefold() not in allowed:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION:
            if (detail or "").casefold() == "load_extension":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    ticks = 0

    def stop_long_query() -> int:
        """Stop the query after about 100,000 SQLite steps. Non-zero means stop."""
        nonlocal ticks
        ticks += 1
        return int(ticks > 100)

    connection.set_authorizer(authorize)
    connection.set_progress_handler(stop_long_query, 1000)
    try:
        yield connection
    finally:
        connection.close()


def validate_query(
    db: SQLDatabase,
    query: str,
    allowed_tables: Collection[str] | None = None,
) -> None:
    """Check one bounded read-only query. Raise an error if the check fails."""
    is_select = re.match(r"^\s*(SELECT|WITH)\b", query, re.IGNORECASE)
    if len(query) > MAX_QUERY_CHARS or not is_select:
        raise ValueError(
            "Return one SELECT or read-only WITH query "
            f"of at most {MAX_QUERY_CHARS} characters."
        )
    with read_connection(db, allowed_tables) as connection:
        connection.execute("EXPLAIN " + query).fetchall()


def read_query(
    db: SQLDatabase,
    query: str,
    allowed_tables: Collection[str] | None = None,
    max_rows: int = MAX_ROWS,
) -> tuple[list[str], list[Row]]:
    """Run a checked read-only query. Return the column names and at most max_rows rows."""
    validate_query(db, query, allowed_tables)
    with read_connection(db, allowed_tables) as connection:
        cursor = connection.execute(query)
        columns = [column[0] for column in cursor.description]
        rows = [
            tuple(
                value[:MAX_TEXT_CHARS] if isinstance(value, str) else value
                for value in row
            )
            for row in cursor.fetchmany(max_rows)
        ]
    return columns, rows


# ---------------------------------------------------------------------------
# 6. The graph nodes
#
# Run order:
#   prepare -> generate_sql -> validate_sql -> execute_sql -> summarize
# If validate_sql or execute_sql fails, route picks retry or stop.
# ---------------------------------------------------------------------------


class SQLNodes:
    """Implement SQL tasks while the lesson file defines every graph edge."""

    def __init__(
        self,
        model: BaseChatModel,
        *,
        max_attempts: int = 2,
        restrict_tables: bool = False,
        max_rows: int = MAX_ROWS,
    ) -> None:
        """Set the model, attempt limit, row limit, and optional public table policy."""
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")
        if max_rows < 1:
            raise ValueError("max_rows must be at least 1.")
        self.model = model
        self.max_attempts = max_attempts
        self.restrict_tables = restrict_tables
        self.max_rows = max_rows

    def allowed_tables(self, context: SQLContext) -> set[str] | None:
        """Choose table access from trusted runtime context. None means all tables."""
        if self.restrict_tables and not context.is_employee:
            return PUBLIC_TABLES
        return None

    def prepare(self, state: SQLState, runtime: Runtime[SQLContext]) -> PrepareOutput:
        """Load the permitted schema and reset fields for this question."""
        # Schema discovery is a fixed code operation, not a model-selected tool.
        with read_connection(runtime.context.db) as connection:
            tables = connection.execute(
                "SELECT name, sql FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        allowed = self.allowed_tables(runtime.context)
        schema = "\n".join(
            definition
            for name, definition in tables
            if definition and (allowed is None or name in allowed)
        )
        output: PrepareOutput = {
            "schema": schema,
            "sql": "",
            "rows": [],
            "columns": [],
            "truncated": False,
            "answer": "",
            "error": "",
            "attempts": 0,
            "approval": "",
        }
        if allowed is not None:
            # Public turns must not inherit private data from a saved conversation.
            output["history"] = Overwrite([])
        return output

    def generate_sql(self, state: SQLState) -> GenerateSQLOutput:
        """Ask the model for one SQL query, never for a workflow decision."""
        request = f"Schema:\n{state['schema']}\n\nQuestion: {state['question']}"
        if state["error"]:
            request += (
                f"\nThe previous query failed. Correct this error: {state['error']}"
            )
        response = self.model.invoke(
            [
                SystemMessage(
                    content=GENERATE_SQL_PROMPT.format(max_rows=self.max_rows)
                ),
                *state.get("history", [])[-HISTORY_MESSAGES:],
                HumanMessage(content=request),
            ]
        )
        try:
            query, error = unfence(plain_content(response)), ""
        except ValueError as exception:
            query, error = "", str(exception)
        return {"sql": query, "error": error, "attempts": state["attempts"] + 1}

    def validate_sql(
        self, state: SQLState, runtime: Runtime[SQLContext]
    ) -> ValidateSQLOutput:
        """Reject invalid syntax, writes, and unauthorized table access."""
        if state["error"]:
            return {"error": state["error"]}
        try:
            validate_query(
                runtime.context.db,
                state["sql"],
                self.allowed_tables(runtime.context),
            )
        except (ValueError, sqlite3.Error) as exception:
            return {"error": str(exception)}
        return {"error": ""}

    def execute_sql(
        self, state: SQLState, runtime: Runtime[SQLContext]
    ) -> ExecuteSQLOutput:
        """Run the validated query with database-level read-only controls."""
        try:
            # Read one extra row to detect that the result was cut off.
            columns, rows = read_query(
                runtime.context.db,
                state["sql"],
                self.allowed_tables(runtime.context),
                max_rows=self.max_rows + 1,
            )
        except (ValueError, sqlite3.Error) as exception:
            return {
                "columns": [],
                "rows": [],
                "truncated": False,
                "error": str(exception),
            }
        return {
            "columns": columns,
            "rows": rows[: self.max_rows],
            "truncated": len(rows) > self.max_rows,
            "error": "",
        }

    def route(self, state: SQLState) -> Route:
        """Choose success, retry, or stop using code and an attempt counter."""
        if not state["error"]:
            return "ready"
        if state["attempts"] < self.max_attempts:
            return "retry"
        return "stop"

    def summarize(self, state: SQLState) -> SummarizeOutput:
        """Ask the model to describe only the returned database rows."""
        results = {
            "question": state["question"],
            "sql": state["sql"],
            "columns": state["columns"],
            "rows": state["rows"],
            "row_limit": self.max_rows,
            "truncated": state.get("truncated", False),
        }
        response = self.model.invoke(
            [
                SystemMessage(content=SUMMARIZE_PROMPT),
                HumanMessage(content=json.dumps(results, default=str)),
            ]
        )
        try:
            answer, error = plain_content(response), ""
        except ValueError as exception:
            answer, error = "The model did not return a valid summary.", str(exception)
        history_answer = (
            f"{answer}\nSQL used: {state['sql']}\n"
            f"Rows: {json.dumps(state['rows'], default=str)}"
        )
        return {
            "answer": answer,
            "error": error,
            "history": [
                HumanMessage(content=state["question"]),
                AIMessage(content=history_answer),
            ],
        }

    def stop(self, state: SQLState) -> StopOutput:
        """Return a controlled failure without another model call."""
        return {"answer": f"The workflow stopped: {state['error']}"}
