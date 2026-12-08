"""An append-only bitemporal store: DuckDB queries over immutable Parquet parts.

Layout on disk:

    <root>/events/part-000001-<id>.parquet
    <root>/facts/part-000001-<id>.parquet
    <root>/entities/part-000001-<id>.parquet
    <root>/_manifest.jsonl          one line per part: table, file, rows, sha256

Invariants:
- Append-only. A part file is written once and never rewritten. `verify()` re-hashes every
  part against the manifest, so an edited part is detected.
- Rows are identified by a natural key (schemas.NATURAL_KEYS). Appending a row whose key is
  already stored is a no-op: the first version seen is kept, never overwritten. A restated
  figure has a new accession, so it is a new row with its own known_at.
- known_at is when the public could first know the row (an SEC acceptance time), never the
  event date or the period end.
- asof(entity, t) returns only rows with known_at <= t. Identity rows with no known_at are
  flagged as_of_safe = false and are returned only when the caller opts in.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from asofkit.schemas import NATURAL_KEYS, SCHEMAS, SORT_KEYS, SchemaError, to_arrow
from asofkit.timeutil import to_utc

TABLES = ("events", "facts", "entities")
PathArg = str | Path | Sequence[str | Path] | None
MANIFEST = "_manifest.jsonl"


class StoreIntegrityError(RuntimeError):
    pass


class ReadOnlyStoreError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _paths(arg: PathArg) -> list[Path]:
    if arg is None:
        return []
    if isinstance(arg, (str, Path)):
        return [Path(arg)]
    return [Path(a) for a in arg]


def _sql_str(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def _arrow(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> pa.Table:
    """Run a query and fetch every row as an Arrow table (DuckDB 1.x and 2.x method names)."""
    rel = con.sql(sql, params=params or None)
    for name in ("to_arrow_table", "fetch_arrow_table", "arrow"):
        method = getattr(rel, name, None)
        if method is not None:
            return method()
    raise RuntimeError("this DuckDB version has no Arrow export on relations")


def write_parquet(table: pa.Table, path: Path) -> None:
    """Deterministic single-file Parquet write (same input, same bytes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".parquet")
    os.close(fd)
    try:
        pq.write_table(table, tmp, compression="zstd", write_statistics=True)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


@dataclass(frozen=True)
class AsOfView:
    """Rows visible for one entity (or all, when entity_id is None).

    For asof(): every row has known_at <= t (plus opted-in identity rows).
    For diff(): every row has t_from < known_at <= t.
    """

    entity_id: str | None
    t: pd.Timestamp
    t_from: pd.Timestamp | None
    events: pd.DataFrame
    facts: pd.DataFrame

    def latest_facts(self) -> pd.DataFrame:
        """The most recently known value per (entity, attribute, period, unit)."""
        if self.facts.empty:
            return self.facts.copy()
        keys = ["entity_id", "attribute", "period_start", "period_end", "unit"]
        ordered = self.facts.sort_values(
            ["known_at", "accession"], kind="stable", na_position="first"
        )
        latest = ordered.groupby(keys, dropna=False, sort=False).tail(1)
        return latest.sort_values(
            ["entity_id", "attribute", "period_end", "period_start"],
            kind="stable",
            na_position="first",
        ).reset_index(drop=True)


class AsOfStore:
    """Append-only bitemporal store. See the module docstring for the invariants."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self._fixed: dict[str, list[Path]] | None = None
        self._con = duckdb.connect(":memory:")
        self._con.execute("SET TimeZone = 'UTC'")

    @classmethod
    def from_parquet(
        cls,
        *,
        events: PathArg = None,
        facts: PathArg = None,
        entities: PathArg = None,
    ) -> AsOfStore:
        """A read-only store over Parquet files, such as data/public/*.parquet.

        Each argument is one path or a list of paths with that table's exact schema.
        """
        store = cls.__new__(cls)
        store.root = Path(".")
        store._fixed = {
            "events": _paths(events),
            "facts": _paths(facts),
            "entities": _paths(entities),
        }
        store._con = duckdb.connect(":memory:")
        store._con.execute("SET TimeZone = 'UTC'")
        return store

    @property
    def read_only(self) -> bool:
        return self._fixed is not None

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> AsOfStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---- files -------------------------------------------------------------------------

    def parts(self, table: str) -> list[Path]:
        if table not in TABLES:
            raise KeyError(table)
        if self._fixed is not None:
            return list(self._fixed[table])
        return sorted((self.root / table).glob("part-*.parquet"))

    def _manifest(self) -> list[dict]:
        path = self.root / MANIFEST
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line]

    def verify(self) -> None:
        """Raise StoreIntegrityError if any part was edited, removed, or added outside append."""
        if self._fixed is not None:
            return
        listed = {(m["table"], m["file"]): m for m in self._manifest()}
        for table in TABLES:
            for part in self.parts(table):
                entry = listed.pop((table, part.name), None)
                if entry is None:
                    raise StoreIntegrityError(f"{part} is not in the manifest")
                if _sha256(part) != entry["sha256"]:
                    raise StoreIntegrityError(f"{part} changed after it was written")
        if listed:
            missing = ", ".join(f"{t}/{f}" for t, f in listed)
            raise StoreIntegrityError(f"parts missing from disk: {missing}")

    def _relation(self, table: str) -> str | None:
        files = self.parts(table)
        if not files:
            return None
        listing = ", ".join(_sql_str(str(p)) for p in files)
        return f"read_parquet([{listing}])"

    def _query(self, table: str, sql: str, params: list | None = None) -> pd.DataFrame:
        rel = self._relation(table)
        if rel is None:
            return SCHEMAS[table].empty_table().to_pandas()
        arrow = _arrow(self._con, sql.format(rel=rel), params)
        return arrow.cast(SCHEMAS[table]).to_pandas()

    def _order_by(self, table: str) -> str:
        return ", ".join(f"{c} NULLS FIRST" for c in SORT_KEYS[table])

    # ---- writes ------------------------------------------------------------------------

    def append(self, table: str, df: pd.DataFrame) -> int:
        """Append rows. Returns how many were new. Existing rows are never changed."""
        if self.read_only:
            raise ReadOnlyStoreError("this store was opened read-only from Parquet files")
        arrow = to_arrow(table, df)
        self._check_rows(table, arrow)
        if arrow.num_rows == 0:
            return 0
        self.verify()
        keys = NATURAL_KEYS[table]
        indexed = arrow.append_column("__i", pa.array(range(arrow.num_rows), pa.int64()))
        self._con.register("__new", indexed)
        try:
            partition = ", ".join(keys)
            dedup = (
                f"SELECT * FROM (SELECT *, row_number() OVER (PARTITION BY {partition} "
                f"ORDER BY __i) AS __rn FROM __new) WHERE __rn = 1"
            )
            rel = self._relation(table)
            if rel is not None:
                match = " AND ".join(f"e.{k} IS NOT DISTINCT FROM n.{k}" for k in keys)
                dedup = (
                    f"SELECT n.* FROM ({dedup}) n WHERE NOT EXISTS "
                    f"(SELECT 1 FROM {rel} e WHERE {match})"
                )
            cols = ", ".join(SCHEMAS[table].names)
            fresh = _arrow(self._con, f"SELECT {cols} FROM ({dedup}) ORDER BY __i").cast(
                SCHEMAS[table]
            )
        finally:
            self._con.unregister("__new")
        if fresh.num_rows == 0:
            return 0
        self._write_part(table, fresh)
        return fresh.num_rows

    def _check_rows(self, table: str, arrow: pa.Table) -> None:
        if table == "events":
            if arrow.column("known_at").null_count:
                raise SchemaError("events: every event needs a known_at")
        elif table == "facts":
            known = arrow.column("known_at").to_pylist()
            safe = arrow.column("as_of_safe").to_pylist()
            for k, s in zip(known, safe, strict=True):
                if s is None:
                    raise SchemaError("facts: as_of_safe must be true or false")
                if s and k is None:
                    raise SchemaError(
                        "facts: a row without known_at must be flagged as_of_safe = false"
                    )
        if table in ("events", "facts") and arrow.column("is_synthetic").null_count:
            raise SchemaError(f"{table}: is_synthetic must be set on every row")

    def _write_part(self, table: str, arrow: pa.Table) -> Path:
        seq = len(self.parts(table)) + 1
        path = self.root / table / f"part-{seq:06d}-{uuid.uuid4().hex[:8]}.parquet"
        if path.exists():
            raise StoreIntegrityError(f"refusing to overwrite {path}")
        write_parquet(arrow, path)
        entry = {"table": table, "file": path.name, "rows": arrow.num_rows, "sha256": _sha256(path)}
        with (self.root / MANIFEST).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")
        return path

    # ---- reads -------------------------------------------------------------------------

    def read(self, table: str) -> pd.DataFrame:
        """Every stored row, in a deterministic order."""
        return self._query(table, f"SELECT * FROM {{rel}} ORDER BY {self._order_by(table)}")

    def export(self, table: str, path: str | Path) -> Path:
        """Write the whole table to one deterministic Parquet file."""
        rel = self._relation(table)
        if rel is None:
            arrow = SCHEMAS[table].empty_table()
        else:
            arrow = _arrow(self._con, f"SELECT * FROM {rel} ORDER BY {self._order_by(table)}").cast(
                SCHEMAS[table]
            )
        out = Path(path)
        write_parquet(arrow, out)
        return out

    def entity(self, entity_id: str) -> dict | None:
        """The most recently appended identity row for an entity. Not as-of safe."""
        frames = [pq.read_table(p).cast(SCHEMAS["entities"]) for p in self.parts("entities")]
        if not frames:
            return None
        df = pa.concat_tables(frames).to_pandas()
        hit = df[df["entity_id"] == entity_id]
        if hit.empty:
            return None
        return hit.iloc[-1].to_dict()

    def asof(self, entity_id: str | None, t: object, *, include_unsafe: bool = False) -> AsOfView:
        """Rows known at or before t. entity_id None means every entity.

        include_unsafe adds identity facts flagged as_of_safe = false (known_at null).
        A row with known_at > t is never returned, whatever the flags.
        """
        ts = to_utc(t)
        when = ts.to_pydatetime()
        ent = [entity_id, entity_id]
        events = self._query(
            "events",
            "SELECT * FROM {rel} WHERE (? IS NULL OR entity_id = ?) "
            f"AND known_at IS NOT NULL AND known_at <= ? ORDER BY {self._order_by('events')}",
            [*ent, when],
        )
        facts = self._query(
            "facts",
            "SELECT * FROM {rel} WHERE (? IS NULL OR entity_id = ?) AND ("
            "(as_of_safe AND known_at IS NOT NULL AND known_at <= ?) OR "
            "(? AND NOT as_of_safe AND (known_at IS NULL OR known_at <= ?))"
            f") ORDER BY {self._order_by('facts')}",
            [*ent, when, include_unsafe, when],
        )
        return AsOfView(entity_id, ts, None, events, facts)

    def diff(self, entity_id: str | None, t1: object, t2: object) -> AsOfView:
        """Rows that became known in (t1, t2]."""
        a, b = to_utc(t1), to_utc(t2)
        if b < a:
            raise ValueError("diff needs t1 <= t2")
        ent = [entity_id, entity_id]
        lo, hi = a.to_pydatetime(), b.to_pydatetime()
        events = self._query(
            "events",
            "SELECT * FROM {rel} WHERE (? IS NULL OR entity_id = ?) "
            "AND known_at > ? AND known_at <= ? "
            f"ORDER BY {self._order_by('events')}",
            [*ent, lo, hi],
        )
        facts = self._query(
            "facts",
            "SELECT * FROM {rel} WHERE (? IS NULL OR entity_id = ?) AND as_of_safe "
            f"AND known_at > ? AND known_at <= ? ORDER BY {self._order_by('facts')}",
            [*ent, lo, hi],
        )
        return AsOfView(entity_id, b, a, events, facts)


def row_id(table: str, row: dict | pd.Series) -> str:
    """A stable id for one stored row, derived from its natural key."""
    values = []
    for k in NATURAL_KEYS[table]:
        v = row[k]
        if v is None or (not isinstance(v, str) and pd.isna(v)):
            values.append("")
        elif isinstance(v, float):
            values.append(repr(v))
        else:
            values.append(str(v))
    digest = hashlib.sha256("\x1f".join([table, *values]).encode("utf-8")).hexdigest()
    prefix = {"events": "ev", "facts": "fa", "entities": "en"}[table]
    return f"{prefix}_{digest[:16]}"


def with_row_ids(table: str, df: pd.DataFrame, column: str = "row_id") -> pd.DataFrame:
    """Copy of df with a stable row id column added (for citing evidence)."""
    out = df.copy()
    out[column] = [row_id(table, r) for r in out.to_dict("records")]
    return out
