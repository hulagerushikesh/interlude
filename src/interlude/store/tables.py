"""Write rows to Parquet and read them back.

Layout on disk:

    <root>/tables/<table>/<run_id>/<part>.parquet

A "part" is one batch of rows from one run, for example the score errors of
one checkpoint. Parts are never overwritten (CLAUDE.md: "Never overwrite
results"). A part is written under a temporary name and renamed at the end, so
a crash cannot leave a half-written file that looks complete.
"""

import os
import types
import typing
from collections.abc import Sequence
from pathlib import Path

import duckdb

from interlude.store.records import Row

_SQL_TYPES: dict[type, str] = {int: "BIGINT", float: "DOUBLE", str: "VARCHAR"}


def part_path(root: Path, table: str, run_id: str, part: str) -> Path:
    return root / "tables" / table / run_id / f"{part}.parquet"


def part_exists(root: Path, table: str, run_id: str, part: str) -> bool:
    return part_path(root, table, run_id, part).exists()


def write_part(root: Path, run_id: str, part: str, rows: Sequence[Row]) -> Path:
    """Write rows (all of one table) as a new part. Refuses to overwrite."""
    if not rows:
        raise ValueError("refusing to write an empty part")
    row_type = type(rows[0])
    if any(type(row) is not row_type for row in rows):
        raise TypeError("all rows in a part must belong to the same table")
    target = part_path(root, row_type.table, run_id, part)
    if target.exists():
        raise FileExistsError(f"{target} already exists; results are never overwritten")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".parquet.tmp")

    columns = _columns(row_type)
    connection = duckdb.connect()
    try:
        definition = ", ".join(f'"{name}" {sql_type}' for name, sql_type in columns)
        connection.execute(f"CREATE TABLE part ({definition})")
        placeholders = ", ".join("?" for _ in columns)
        connection.executemany(
            f"INSERT INTO part VALUES ({placeholders})",
            [[getattr(row, name) for name, _ in columns] for row in rows],
        )
        connection.execute(f"COPY part TO {_quote(temporary)} (FORMAT PARQUET)")
    finally:
        connection.close()
    os.replace(temporary, target)
    return target


def read_table[R: Row](root: Path, row_type: type[R]) -> list[R]:
    """Read every stored row of one table, across all runs, as typed records."""
    directory = root / "tables" / row_type.table
    if not directory.exists() or not any(directory.glob("*/*.parquet")):
        return []
    names = [name for name, _ in _columns(row_type)]
    connection = duckdb.connect()
    try:
        pattern = _quote(directory / "*" / "*.parquet")
        # union_by_name: parts written before a column was added lack it. Such
        # a column is read back as missing rather than failing, because stored
        # results are never rewritten to add it.
        source = f"read_parquet({pattern}, union_by_name = true)"
        present = {
            column[0]
            for column in connection.execute(f"SELECT * FROM {source} LIMIT 0").description
        }
        selected = ", ".join(
            f'"{name}"' if name in present else f'NULL AS "{name}"' for name in names
        )
        query = f"SELECT {selected} FROM {source}"
        fetched = connection.execute(query).fetchall()
    finally:
        connection.close()
    return [row_type(**dict(zip(names, values, strict=True))) for values in fetched]


def _columns(row_type: type[Row]) -> list[tuple[str, str]]:
    """Column names and SQL types, read from the record's type hints."""
    columns: list[tuple[str, str]] = []
    for name, field in row_type.model_fields.items():
        columns.append((name, _sql_type(field.annotation, name)))
    return columns


def _sql_type(annotation: object, name: str) -> str:
    origin = typing.get_origin(annotation)
    if origin is typing.Literal:
        return "VARCHAR"
    if origin is types.UnionType or origin is typing.Union:
        inner = [arg for arg in typing.get_args(annotation) if arg is not type(None)]
        if len(inner) != 1:
            raise TypeError(f"column {name}: only 'T | None' unions are supported")
        return _sql_type(inner[0], name)
    if isinstance(annotation, type) and annotation in _SQL_TYPES:
        return _SQL_TYPES[annotation]
    raise TypeError(f"column {name}: no SQL type known for {annotation!r}")


def _quote(path: Path) -> str:
    """Quote a path for use inside a SQL string."""
    return "'" + str(path).replace("'", "''") + "'"
