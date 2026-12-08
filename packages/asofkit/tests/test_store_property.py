"""Property tests: asof never returns a row with known_at > t, and never drops one <= t."""

from __future__ import annotations

import datetime as dt
import tempfile
from pathlib import Path

import pandas as pd
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from asofkit.schemas import COLUMNS
from asofkit.store import AsOfStore

BASE = pd.Timestamp("2024-01-01T00:00:00Z")
ENTITIES = ("cik:0000000001", "cik:0000000002", "cik:0000000003")

# Offsets in seconds. A small range makes ties and exact boundary hits common.
offsets = st.integers(min_value=0, max_value=200)
maybe_offset = st.one_of(st.none(), offsets)


@st.composite
def fact_rows(draw) -> list[dict]:
    n = draw(st.integers(min_value=0, max_value=25))
    rows = []
    for i in range(n):
        off = draw(maybe_offset)
        rows.append(
            {
                "entity_id": draw(st.sampled_from(ENTITIES)),
                "attribute": draw(st.sampled_from(["revenue", "cash", "identity:sic"])),
                "period_start": None,
                "period_end": dt.date(2023, 12, 31),
                "value": float(i),
                "unit": "USD",
                "known_at": None if off is None else BASE + pd.Timedelta(seconds=off),
                "accession": f"acc-{i}",
                "source_url": "https://www.sec.gov/x",
                "retrieved_at": BASE,
                "method": "property",
                # Rows without known_at must be flagged; dated rows may be either.
                "as_of_safe": False if off is None else draw(st.booleans()),
                "is_synthetic": True,
            }
        )
    return rows


@st.composite
def event_rows(draw) -> list[dict]:
    n = draw(st.integers(min_value=0, max_value=25))
    return [
        {
            "entity_id": draw(st.sampled_from(ENTITIES)),
            "event_type": "officer_or_director_change",
            "item_code": "5.02",
            "event_time": dt.date(2023, 12, 31),
            "known_at": BASE + pd.Timedelta(seconds=draw(offsets)),
            "accession": f"ev-{i}",
            "source_url": "https://www.sec.gov/y",
            "retrieved_at": BASE,
            "is_synthetic": True,
        }
        for i in range(n)
    ]


def _accs(df: pd.DataFrame) -> set[str]:
    return set(df["accession"].tolist())


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    facts=fact_rows(),
    events=event_rows(),
    queries=st.lists(offsets, min_size=1, max_size=4),
    entity=st.one_of(st.none(), st.sampled_from(ENTITIES)),
    split=st.integers(min_value=0, max_value=25),
)
def test_asof_matches_the_definition(facts, events, queries, entity, split) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = AsOfStore(Path(tmp))
        # Append in two batches so queries span more than one Parquet part.
        for chunk in (facts[:split], facts[split:]):
            store.append("facts", pd.DataFrame(chunk, columns=COLUMNS["facts"]))
        for chunk in (events[:split], events[split:]):
            store.append("events", pd.DataFrame(chunk, columns=COLUMNS["events"]))

        def mine(r: dict) -> bool:
            return entity is None or r["entity_id"] == entity

        for q in queries:
            t = BASE + pd.Timedelta(seconds=q)
            view = store.asof(entity, t)
            unsafe_view = store.asof(entity, t, include_unsafe=True)

            # Never a row from the future.
            for df in (view.facts, view.events, unsafe_view.facts):
                assert (df["known_at"].dropna() <= t).all()

            # Never a dropped row from the past.
            want_facts = {
                r["accession"]
                for r in facts
                if mine(r) and r["as_of_safe"] and r["known_at"] is not None and r["known_at"] <= t
            }
            want_unsafe = want_facts | {
                r["accession"]
                for r in facts
                if mine(r) and not r["as_of_safe"] and (r["known_at"] is None or r["known_at"] <= t)
            }
            want_events = {r["accession"] for r in events if mine(r) and r["known_at"] <= t}
            assert _accs(view.facts) == want_facts
            assert _accs(unsafe_view.facts) == want_unsafe
            assert _accs(view.events) == want_events

        # diff(t1, t2) is exactly asof(t2) minus asof(t1).
        lo, hi = sorted([queries[0], queries[-1]])
        t1, t2 = BASE + pd.Timedelta(seconds=lo), BASE + pd.Timedelta(seconds=hi)
        d = store.diff(entity, t1, t2)
        assert _accs(d.facts) == _accs(store.asof(entity, t2).facts) - _accs(
            store.asof(entity, t1).facts
        )
        assert _accs(d.events) == _accs(store.asof(entity, t2).events) - _accs(
            store.asof(entity, t1).events
        )
        store.close()
