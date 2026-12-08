from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from asofkit.schemas import COLUMNS, SchemaError
from asofkit.store import (
    AsOfStore,
    ReadOnlyStoreError,
    StoreIntegrityError,
    row_id,
    with_row_ids,
)
from asofkit.timeutil import NaiveDatetimeError

E = "cik:0000000001"
T = pd.Timestamp("2024-05-01T20:00:00Z")


def fact(**kw) -> dict:
    base = {
        "entity_id": E,
        "attribute": "revenue",
        "period_start": dt.date(2024, 1, 1),
        "period_end": dt.date(2024, 3, 31),
        "value": 100.0,
        "unit": "USD",
        "known_at": T,
        "accession": "0000000001-24-000001",
        "source_url": "https://www.sec.gov/x",
        "retrieved_at": pd.Timestamp("2026-12-08T00:00:00Z"),
        "method": "test",
        "as_of_safe": True,
        "is_synthetic": False,
    }
    base.update(kw)
    return base


def event(**kw) -> dict:
    base = {
        "entity_id": E,
        "event_type": "officer_or_director_change",
        "item_code": "5.02",
        "event_time": dt.date(2024, 4, 29),
        "known_at": T,
        "accession": "0000000001-24-000002",
        "source_url": "https://www.sec.gov/y",
        "retrieved_at": pd.Timestamp("2026-12-08T00:00:00Z"),
        "is_synthetic": False,
    }
    base.update(kw)
    return base


def frame(table: str, rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=COLUMNS[table])


@pytest.fixture
def store(tmp_path: Path) -> AsOfStore:
    return AsOfStore(tmp_path / "store")


def test_asof_boundary_is_inclusive(store: AsOfStore) -> None:
    store.append("facts", frame("facts", [fact()]))
    store.append("events", frame("events", [event()]))
    at = store.asof(E, T)
    assert len(at.facts) == 1 and len(at.events) == 1
    before = store.asof(E, T - pd.Timedelta(microseconds=1))
    assert before.facts.empty and before.events.empty


def test_asof_refuses_naive_time(store: AsOfStore) -> None:
    with pytest.raises(NaiveDatetimeError):
        store.asof(E, dt.datetime(2024, 5, 1, 20))


def test_append_is_idempotent_and_first_seen_wins(store: AsOfStore) -> None:
    assert store.append("facts", frame("facts", [fact()])) == 1
    later = fact(retrieved_at=pd.Timestamp("2027-01-01T00:00:00Z"), method="refetch")
    assert store.append("facts", frame("facts", [later, later])) == 0
    rows = store.read("facts")
    assert len(rows) == 1 and rows["method"].iloc[0] == "test"
    assert len(store.parts("facts")) == 1


def test_duplicates_inside_one_batch(store: AsOfStore) -> None:
    assert store.append("events", frame("events", [event(), event()])) == 1


def test_restatement_is_a_new_row(store: AsOfStore) -> None:
    t2 = pd.Timestamp("2025-05-01T20:00:00Z")
    store.append("facts", frame("facts", [fact()]))
    store.append("facts", frame("facts", [fact(value=97.0, known_at=t2, accession="R")]))
    mid = store.asof(E, pd.Timestamp("2024-12-31T00:00:00Z"))
    assert mid.latest_facts()["value"].tolist() == [100.0]
    late = store.asof(E, t2)
    assert len(late.facts) == 2
    assert late.latest_facts()["value"].tolist() == [97.0]


def test_identity_rows_need_opt_in(store: AsOfStore) -> None:
    ident = fact(
        attribute="identity:sic",
        period_start=None,
        period_end=None,
        value=3674.0,
        unit="sic_code",
        known_at=None,
        accession=None,
        as_of_safe=False,
    )
    store.append("facts", frame("facts", [fact(), ident]))
    assert store.asof(E, T).facts["attribute"].tolist() == ["revenue"]
    both = store.asof(E, T, include_unsafe=True).facts
    assert set(both["attribute"]) == {"revenue", "identity:sic"}
    early = store.asof(E, T - pd.Timedelta(days=1), include_unsafe=True).facts
    assert early["attribute"].tolist() == ["identity:sic"]


def test_rows_without_known_at_must_be_flagged(store: AsOfStore) -> None:
    with pytest.raises(SchemaError):
        store.append("facts", frame("facts", [fact(known_at=None)]))
    with pytest.raises(SchemaError):
        store.append("events", frame("events", [event(known_at=None)]))


def test_columns_must_match_exactly(store: AsOfStore) -> None:
    df = frame("facts", [fact()])
    with pytest.raises(SchemaError):
        store.append("facts", df.assign(extra=1))
    with pytest.raises(SchemaError):
        store.append("facts", df[list(reversed(df.columns))])
    with pytest.raises(SchemaError):
        store.append("facts", frame("facts", [fact(known_at=dt.datetime(2024, 5, 1))]))


def test_diff_returns_rows_known_in_half_open_window(store: AsOfStore) -> None:
    t1, t2 = T, T + pd.Timedelta(days=10)
    store.append(
        "facts",
        frame(
            "facts",
            [
                fact(accession="a", known_at=t1),
                fact(accession="b", known_at=t1 + pd.Timedelta(seconds=1), value=1.0),
                fact(accession="c", known_at=t2, value=2.0),
                fact(accession="d", known_at=t2 + pd.Timedelta(seconds=1), value=3.0),
            ],
        ),
    )
    d = store.diff(E, t1, t2)
    assert sorted(d.facts["accession"]) == ["b", "c"]
    with pytest.raises(ValueError):
        store.diff(E, t2, t1)


def test_entity_filter_and_all_entities(store: AsOfStore) -> None:
    other = "cik:0000000002"
    store.append("events", frame("events", [event(), event(entity_id=other)]))
    assert store.asof(E, T).events["entity_id"].tolist() == [E]
    assert len(store.asof(None, T).events) == 2


def test_tampering_is_detected(store: AsOfStore) -> None:
    store.append("facts", frame("facts", [fact()]))
    part = store.parts("facts")[0]
    part.write_bytes(part.read_bytes() + b"x")
    with pytest.raises(StoreIntegrityError):
        store.verify()
    with pytest.raises(StoreIntegrityError):
        store.append("facts", frame("facts", [fact(accession="new")]))


def test_unlisted_part_is_detected(store: AsOfStore, tmp_path: Path) -> None:
    store.append("facts", frame("facts", [fact()]))
    extra = store.root / "facts" / "part-999999-deadbeef.parquet"
    extra.write_bytes(store.parts("facts")[0].read_bytes())
    with pytest.raises(StoreIntegrityError):
        store.verify()


def test_export_is_deterministic_and_reopens_read_only(store: AsOfStore, tmp_path: Path) -> None:
    store.append("facts", frame("facts", [fact(accession="b"), fact(accession="a", value=2.0)]))
    p1 = store.export("facts", tmp_path / "f1.parquet")
    p2 = store.export("facts", tmp_path / "f2.parquet")
    assert p1.read_bytes() == p2.read_bytes()
    ro = AsOfStore.from_parquet(facts=p1)
    assert ro.read_only
    assert len(ro.asof(E, T).facts) == 2
    assert ro.asof(E, T).events.empty
    with pytest.raises(ReadOnlyStoreError):
        ro.append("facts", frame("facts", [fact(accession="z")]))
    two = AsOfStore.from_parquet(facts=[p1, p2])
    assert len(two.read("facts")) == 4


def test_entity_returns_latest_identity(store: AsOfStore) -> None:
    row = {
        "entity_id": E,
        "cik": "0000000001",
        "lei": None,
        "qid": None,
        "name": "OLD NAME",
        "former_names": "[]",
        "sic": "3674",
        "country": "US",
    }
    store.append("entities", frame("entities", [row]))
    store.append("entities", frame("entities", [{**row, "name": "NEW NAME"}]))
    assert store.entity(E)["name"] == "NEW NAME"
    assert store.entity("cik:0000009999") is None


def test_row_ids_are_stable_and_distinct() -> None:
    a = row_id("facts", fact())
    assert a == row_id("facts", fact(retrieved_at=pd.Timestamp("2030-01-01T00:00:00Z")))
    assert a != row_id("facts", fact(value=101.0))
    assert a.startswith("fa_")
    df = with_row_ids("events", frame("events", [event()]))
    assert df["row_id"].iloc[0].startswith("ev_")
