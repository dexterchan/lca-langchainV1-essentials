"""Provide a minimal local replacement for langchain_community SQLDatabase.

It covers the subset used in this course:
from_uri, run, get_usable_table_names, get_table_info, and dialect.

langchain-community is being sunset (see
https://github.com/langchain-ai/langchain-community/issues/674) and even importing it
now raises a DeprecationWarning. This avoids the dependency entirely using plain
SQLAlchemy, which the original implementation wraps anyway.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from sqlalchemy import MetaData, create_engine, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.schema import CreateTable, Table
from sqlalchemy.sql.sqltypes import NullType


class SQLDatabase:
    """Wrap a SQLAlchemy engine with the small API that the lessons use."""

    def __init__(
        self,
        engine: Engine,
        sample_rows_in_table_info: int = 3,
        max_string_length: int = 300,
    ) -> None:
        """Store the engine and read the table metadata."""
        self._engine = engine
        self._sample_rows_in_table_info = sample_rows_in_table_info
        self._max_string_length = max_string_length
        self._metadata = MetaData()
        self._metadata.reflect(bind=self._engine)

    @classmethod
    def from_uri(cls, database_uri: str, **kwargs: Any) -> SQLDatabase:
        """Create a database from a SQLAlchemy URI, such as sqlite:///Chinook.db."""
        return cls(create_engine(database_uri), **kwargs)

    @property
    def dialect(self) -> str:
        """Return the database dialect name, such as sqlite."""
        return self._engine.dialect.name

    def get_usable_table_names(self) -> list[str]:
        """Return the table names in sorted order."""
        return sorted(t.name for t in self._metadata.sorted_tables)

    def _get_sample_rows(self, table: Table) -> str:
        command = select(table).limit(self._sample_rows_in_table_info)
        columns_str = "\t".join(col.name for col in table.columns)
        try:
            with self._engine.connect() as conn:
                rows = [[str(v)[:100] for v in row] for row in conn.execute(command)]
            sample_rows_str = "\n".join("\t".join(row) for row in rows)
        except ProgrammingError:
            sample_rows_str = ""
        return (
            f"{self._sample_rows_in_table_info} rows from {table.name} table:\n"
            f"{columns_str}\n"
            f"{sample_rows_str}"
        )

    def get_table_info(self, table_names: Iterable[str] | None = None) -> str:
        """Return CREATE TABLE text and sample rows for the selected tables."""
        selected = set(table_names) if table_names is not None else None
        meta_tables = [
            tbl
            for tbl in self._metadata.sorted_tables
            if (selected is None or tbl.name in selected)
            and not (self.dialect == "sqlite" and tbl.name.startswith("sqlite_"))
        ]
        tables = []
        for table in meta_tables:
            for col in list(table.columns):
                if type(col.type) is NullType:
                    table._columns.remove(col)
            create_table = str(CreateTable(table).compile(self._engine)).rstrip()
            sample_rows = self._get_sample_rows(table)
            tables.append(f"{create_table}\n\n/*\n{sample_rows}\n*/")
        tables.sort()
        return "\n\n".join(tables)

    def run(self, command: str, fetch: str = "all") -> str:
        """Run a SQL command and return the rows as text. Use fetch="one" for one row."""
        rows: Sequence[Sequence[Any]]
        with self._engine.begin() as conn:
            cursor = conn.execute(text(command))
            if not cursor.returns_rows:
                return ""
            if fetch == "one":
                first = cursor.fetchone()
                rows = [first] if first is not None else []
            else:
                rows = cursor.fetchall()

        def trunc(v: Any) -> Any:
            if isinstance(v, str) and len(v) > self._max_string_length:
                return v[: self._max_string_length - 3] + "..."
            return v

        result = [tuple(trunc(v) for v in row) for row in rows]
        return str(result) if result else ""
