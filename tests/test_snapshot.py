"""As-of snapshots: the batch path and the single path agree, and nothing is from the future."""

from __future__ import annotations

import math

import pandas as pd
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from backcast.public import BUDGET_ITEMS, SPONSOR_ITEMS
from backcast.snapshot import EVENT_LOOKBACK_DAYS, FEATURE_COLUMNS


def _same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, list) or isinstance(b, list):
        return list(a) == list(b)
    if isinstance(a, float) or isinstance(b, float):
        return math.isclose(float(a), float(b))
    return a == b


@settings(
    max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(i=st.integers(min_value=0, max_value=10**9))
def test_batch_and_single_features_agree(run, i) -> None:
    al = run.led.action_log
    j = i % len(al)
    d = al.iloc[j]
    snap = run.sb.snapshot(d["opportunity_id"], d["decision_time"])
    batch = run.feats.iloc[j]
    for col in FEATURE_COLUMNS:
        assert _same(batch[col], snap.features[col]), (col, batch[col], snap.features[col])


def test_batch_and_single_agree_on_a_fixed_sample_and_the_lookback_edge(run) -> None:
    """Every 9th decision, plus decisions whose latest budget or officer item is too old."""
    al = run.led.action_log.reset_index(drop=True)
    ev = run.sb.events
    t = pd.to_datetime(al["decision_time"], utc=True)
    ent = run.sb.deals.loc[al["opportunity_id"], "account_entity_id"].to_numpy()
    edge = []
    for items in (BUDGET_ITEMS, SPONSOR_ITEMS):
        g = ev[ev["item_code"].isin(items)]
        found = 0
        for j in range(len(al)):
            e = g[(g["entity_id"] == ent[j]) & (g["key"] <= t[j])]
            if not e.empty and (t[j] - e["key"].iloc[-1]).days >= EVENT_LOOKBACK_DAYS:
                edge.append(j)
                found += 1
            if found >= 75:
                break
    assert edge, "the sample must include decisions past the lookback edge"
    for j in sorted(set(range(0, len(al), 9)) | set(edge)):
        d = al.iloc[j]
        snap = run.sb.snapshot(d["opportunity_id"], d["decision_time"])
        batch = run.feats.iloc[j]
        for col in FEATURE_COLUMNS:
            assert _same(batch[col], snap.features[col]), (j, col, batch[col])


@settings(
    max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(i=st.integers(min_value=0, max_value=10**9))
def test_snapshot_holds_only_known_facts(run, i) -> None:
    al = run.led.action_log
    d = al.iloc[i % len(al)]
    t = pd.Timestamp(d["decision_time"])
    snap = run.sb.snapshot(d["opportunity_id"], t)
    assert snap.facts, "a snapshot always holds the first stage record"
    assert all(f.known_at <= t for f in snap.facts)
    assert all(
        f.source_url.startswith(("https://www.sec.gov/", "synthetic://")) for f in snap.facts
    )


def test_snapshot_never_reads_outcomes(run) -> None:
    assert list(run.sb.deals.columns) == [
        "account_entity_id",
        "account_pseudonym",
        "account_sic",
        "created_at",
    ]
