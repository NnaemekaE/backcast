"""Committed public data: offline checks, verification numbers, and an as-of spot check."""

from __future__ import annotations

import pandas as pd

from asofkit import AsOfStore
from backcast.data.build import FILES
from backcast.data.check import DATA, run_checks
from backcast.data.universe import UNIVERSE
from backcast.data.verify_sec import compute, current_block


def test_check_data_passes() -> None:
    c = run_checks(DATA)
    assert c.problems == []
    assert len(c.passed) > 50


def test_verification_block_matches_data() -> None:
    assert current_block() == compute(), "docs/VERIFICATION.md drifted: run `make verify`"


def test_universe_definition() -> None:
    assert len(UNIVERSE) == 30
    assert len({c.cik for c in UNIVERSE}) == 30


def test_asof_on_public_data_hides_the_future() -> None:
    store = AsOfStore.from_parquet(
        events=DATA / FILES["events"],
        facts=[DATA / FILES["facts"], DATA / FILES["identity"]],
        entities=DATA / FILES["entities"],
    )
    t = pd.Timestamp("2024-07-01T13:00:00Z")
    view = store.asof(None, t)
    assert not view.events.empty and not view.facts.empty
    assert (view.events["known_at"] <= t).all()
    assert (view.facts["known_at"] <= t).all()
    assert view.facts["as_of_safe"].all()
    later = store.diff(None, t, pd.Timestamp("2024-10-01T13:00:00Z"))
    assert (later.events["known_at"] > t).all() and not later.events.empty
    ident = store.asof(None, t, include_unsafe=True).facts
    assert ident["attribute"].str.startswith("identity:").any()
    assert store.entity("cik:0000050863")["name"] == "INTEL CORP"
