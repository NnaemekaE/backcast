"""Table schemas. The three store tables carry exactly these columns, in this order."""

from __future__ import annotations

import datetime as dt
from typing import Any

import pandas as pd
import pyarrow as pa

TS = pa.timestamp("us", tz="UTC")

EVENTS_SCHEMA = pa.schema(
    [
        ("entity_id", pa.string()),
        ("event_type", pa.string()),
        ("item_code", pa.string()),
        ("event_time", pa.date32()),
        ("known_at", TS),
        ("accession", pa.string()),
        ("source_url", pa.string()),
        ("retrieved_at", TS),
        ("is_synthetic", pa.bool_()),
    ]
)

FACTS_SCHEMA = pa.schema(
    [
        ("entity_id", pa.string()),
        ("attribute", pa.string()),
        ("period_start", pa.date32()),
        ("period_end", pa.date32()),
        ("value", pa.float64()),
        ("unit", pa.string()),
        ("known_at", TS),
        ("accession", pa.string()),
        ("source_url", pa.string()),
        ("retrieved_at", TS),
        ("method", pa.string()),
        ("as_of_safe", pa.bool_()),
        ("is_synthetic", pa.bool_()),
    ]
)

ENTITIES_SCHEMA = pa.schema(
    [
        ("entity_id", pa.string()),
        ("cik", pa.string()),
        ("lei", pa.string()),
        ("qid", pa.string()),
        ("name", pa.string()),
        ("former_names", pa.string()),
        ("sic", pa.string()),
        ("country", pa.string()),
    ]
)

SCHEMAS: dict[str, pa.Schema] = {
    "events": EVENTS_SCHEMA,
    "facts": FACTS_SCHEMA,
    "entities": ENTITIES_SCHEMA,
}

COLUMNS: dict[str, list[str]] = {name: list(s.names) for name, s in SCHEMAS.items()}

# Rows with the same natural key are the same row. Appending one again is a no-op
# (first seen wins, nothing is ever overwritten).
NATURAL_KEYS: dict[str, tuple[str, ...]] = {
    "events": ("entity_id", "event_type", "item_code", "accession"),
    "facts": (
        "entity_id",
        "attribute",
        "period_start",
        "period_end",
        "unit",
        "accession",
        "value",
    ),
    "entities": tuple(COLUMNS["entities"]),
}

SORT_KEYS: dict[str, tuple[str, ...]] = {
    "events": ("entity_id", "known_at", "accession", "item_code", "event_type"),
    "facts": (
        "entity_id",
        "attribute",
        "period_end",
        "period_start",
        "known_at",
        "accession",
        "value",
    ),
    "entities": ("entity_id", "name"),
}


class SchemaError(ValueError):
    pass


def _to_date(v: Any) -> dt.date | None:
    if v is None or (isinstance(v, float) and pd.isna(v)) or v is pd.NaT:
        return None
    if isinstance(v, str) and not v:
        return None
    if isinstance(v, dt.datetime):
        return v.date()
    if isinstance(v, dt.date):
        return v
    return pd.Timestamp(v).date()


def _to_ts(v: Any) -> pd.Timestamp | None:
    if v is None or v is pd.NaT or (isinstance(v, float) and pd.isna(v)):
        return None
    ts = pd.Timestamp(v)
    if ts is pd.NaT:
        return None
    if ts.tzinfo is None:
        raise SchemaError(f"naive timestamp {v!r}: every timestamp must carry a zone")
    return ts.tz_convert("UTC")


def to_arrow(table: str, df: pd.DataFrame) -> pa.Table:
    """Validate column names exactly and coerce a frame to the table's Arrow schema."""
    schema = SCHEMAS[table]
    expected = list(schema.names)
    got = list(df.columns)
    if got != expected:
        raise SchemaError(f"{table}: columns must be exactly {expected}, got {got}")
    arrays = []
    for field in schema:
        col = df[field.name].tolist()
        if pa.types.is_date32(field.type):
            values = [_to_date(v) for v in col]
        elif pa.types.is_timestamp(field.type):
            values = [_to_ts(v) for v in col]
            values = [None if v is None else v.to_pydatetime() for v in values]
        elif pa.types.is_boolean(field.type):
            values = [None if v is None or pd.isna(v) else bool(v) for v in col]
        elif pa.types.is_floating(field.type):
            values = [None if v is None or pd.isna(v) else float(v) for v in col]
        else:
            values = [
                None if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v)
                for v in col
            ]
        arrays.append(pa.array(values, type=field.type))
    return pa.Table.from_arrays(arrays, schema=schema)


def empty_frame(table: str) -> pd.DataFrame:
    return SCHEMAS[table].empty_table().to_pandas()


def check_arrow_schema(table: str, schema: pa.Schema) -> list[str]:
    """Return problems comparing a Parquet file's schema with the expected one."""
    expected = SCHEMAS[table]
    problems: list[str] = []
    if list(schema.names) != list(expected.names):
        problems.append(f"{table}: columns {list(schema.names)} != {list(expected.names)}")
        return problems
    for got, want in zip(schema, expected, strict=True):
        if not got.type.equals(want.type):
            problems.append(f"{table}.{got.name}: type {got.type} != {want.type}")
    return problems
