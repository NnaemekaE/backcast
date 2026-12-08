from __future__ import annotations

from pathlib import Path

import pandas as pd

from asofkit.canary import (
    check_store_canaries,
    find_canary_leaks,
    make_canaries,
    plant_canaries,
)
from asofkit.store import AsOfStore

ENTS = ["cik:0000000001", "cik:0000000002"]
TIMES = [pd.Timestamp("2024-03-04T14:00:00Z"), pd.Timestamp("2024-06-03T14:00:00Z")]


def planted(tmp_path: Path):
    store = AsOfStore(tmp_path / "s")
    canaries, facts, events = make_canaries(ENTS, TIMES, seed=7)
    assert plant_canaries(store, facts, events) == len(canaries) == 8
    return store, canaries, facts, events


def test_canaries_are_synthetic_and_future_dated(tmp_path: Path) -> None:
    _, canaries, facts, events = planted(tmp_path)
    assert facts["is_synthetic"].all() and events["is_synthetic"].all()
    for c in canaries:
        assert c.known_at > c.decision_time
    # The trap: the event date and period end sit before the decision time.
    assert (pd.to_datetime(events["event_time"]) < TIMES[-1].tz_localize(None)).all()


def test_store_hides_canaries_until_known(tmp_path: Path) -> None:
    store, canaries, _, _ = planted(tmp_path)
    report = check_store_canaries(store, canaries)
    assert report.ok
    assert report.leaked == []
    assert report.reachable_after_known_at == report.planted == 8


def test_event_date_filter_leaks_canaries(tmp_path: Path) -> None:
    store, canaries, _, _ = planted(tmp_path)
    t = TIMES[0]
    events = store.read("events")
    # A buggy consumer that keys on the event date instead of known_at.
    buggy = events[(events["entity_id"] == ENTS[0]) & (events["event_time"] <= t.date())]
    leaks = find_canary_leaks(buggy, canaries)
    assert leaks, "the event-date shortcut should let a canary through"


def test_finds_tokens_in_prompts_and_nested_payloads(tmp_path: Path) -> None:
    _, canaries, _, _ = planted(tmp_path)
    token = canaries[0].token
    assert find_canary_leaks(f"evidence: {token}", canaries)[0].token == token
    nested = {"facts": [{"id": 1, "cite": [token]}], "note": "clean"}
    leak = find_canary_leaks(nested, canaries)
    assert leak and leak[0].where.startswith("$.facts[0].cite")
    assert find_canary_leaks({"clean": "nothing here"}, canaries) == []
    assert find_canary_leaks(token.encode(), canaries)


def test_report_is_not_ok_when_store_returns_nothing(tmp_path: Path) -> None:
    canaries, _, _ = make_canaries(ENTS, TIMES[:1])
    empty = AsOfStore(tmp_path / "empty")
    report = check_store_canaries(empty, canaries)
    assert report.leaked == [] and not report.ok
