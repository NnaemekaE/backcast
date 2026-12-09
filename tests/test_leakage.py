"""The leakage harness. A failure here fails the build.

The canary check plants future-dated facts in every layer and requires that none reaches a
feature, a policy output, a snapshot, or a prompt, while all become visible once known. The
deliberately wrong event-date pipeline must be caught by the same canaries.
"""

from __future__ import annotations

import pandas as pd

from backcast.leakage.canaries import canary_check
from backcast.leakage.contamination_probe import (
    QUARTERS,
    name_matches,
    requests_for,
    score,
    truth_by_quarter,
)
from backcast.leakage.event_date_ablation import ablation
from backcast.leakage.time_shuffle import (
    entity_shifts,
    permutation_p,
    shuffle_events,
    shuffle_public,
    verdict,
)


def test_no_canary_reaches_any_layer(ledger, pub) -> None:
    res = canary_check(ledger, pub, seed=101, n=60)
    assert res.planted == 240
    assert res.leaked_features == 0
    assert res.leaked_policy_outputs == 0
    assert res.leaked_snapshots == 0
    assert res.leaked_prompts == 0
    assert res.reachable_snapshots == res.planted, "canaries must appear once known"
    assert res.reachable_features == res.planted
    assert res.ok


def test_canaries_catch_the_event_date_shortcut(ledger, pub) -> None:
    res = canary_check(ledger, pub, seed=101, n=60, time_key="event_time")
    assert res.leaked > 0
    assert not res.ok


def test_event_date_ablation_counts_real_differences(ledger, pub) -> None:
    ab = ablation(ledger, pub, seed=0)
    assert ab["filings"]["items"] > 0
    assert ab["filings"]["gap_days_median"] > 0
    assert ab["known_at"]["evidence_valid"] == ab["known_at"]["evidence_total"]
    assert ab["shortcut_unknowable_citations"] > 0
    assert 0 < ab["decisions_flags_changed"] <= ab["decisions"]


def test_time_shuffle_keeps_counts_and_moves_dates(pub) -> None:
    ev = shuffle_events(pub.events, seed=3)
    assert len(ev) == len(pub.events)
    assert (ev.groupby("entity_id").size() == pub.events.groupby("entity_id").size()).all()
    assert (ev["item_code"].fillna("") == pub.events["item_code"].fillna("")).all()
    moved = pd.to_datetime(ev["known_at"], utc=True) != pd.to_datetime(
        pub.events["known_at"], utc=True
    )
    assert moved.mean() > 0.99


def test_time_shuffle_moves_revenue_with_the_filings(pub) -> None:
    sh = shuffle_public(pub, seed=3)
    assert len(sh.revenue) == len(pub.revenue)
    assert (sh.revenue.groupby("entity_id").size() == pub.revenue.groupby("entity_id").size()).all()
    before = pub.revenue.sort_values(["entity_id", "known_at"])["known_at"].to_numpy()
    after = sh.revenue.sort_values(["entity_id", "known_at"])["known_at"].to_numpy()
    assert (before != after).mean() > 0.9
    shifts = entity_shifts(list(pub.events["entity_id"]) + list(pub.revenue["entity_id"]), 3)
    e = pub.events["entity_id"].iloc[0]
    one = pd.to_datetime(pub.events.loc[pub.events["entity_id"] == e, "known_at"], utc=True)
    moved = pd.to_datetime(sh.events.loc[sh.events["entity_id"] == e, "known_at"], utc=True)
    span = pd.Timestamp("2026-01-01", tz="UTC") - pd.Timestamp("2023-01-01", tz="UTC")
    assert (((moved - one) % span) == shifts[e] % span).all()


def test_permutation_p_value_and_verdict() -> None:
    assert permutation_p(10, [1, 2, 3]) == 0.25
    assert permutation_p(2, [1, 2, 3]) == 0.75
    assert permutation_p(5, [5] * 99) == 1.0
    assert verdict(0.01) == "real timing beats the shuffles"
    assert verdict(0.2) == "inconclusive at this n"


def test_probe_scoring(pub, ledger) -> None:
    reqs = requests_for(pub, ledger.accounts)
    assert len(reqs) == 2 * len(pub.universe)
    ident = [r for _, kind, r in reqs if kind == "identification"]
    for r in ident:
        for name in pub.universe["name"]:
            assert name not in r.user
        assert "sec.gov" not in r.user
    assert score(pub, {})["identification"]["pending"] == len(pub.universe)
    eid = f"cik:{int(pub.universe['cik'].iloc[0]):010d}"
    truth = truth_by_quarter(pub, eid)
    assert set(truth) == set(QUARTERS)
    answer = {
        "response_text": (
            '{"quarters": ['
            + ",".join(
                f'{{"quarter": "{q}", "item_502_filed": "{"yes" if v else "no"}"}}'
                for q, v in truth.items()
            )
            + "]}"
        )
    }
    s = score(pub, {(eid, "recall"): answer})
    assert s["recall"]["answered"] == len(QUARTERS)
    assert s["recall"]["correct"] == len(QUARTERS)


def test_name_matching() -> None:
    assert name_matches("Intel", "", ["INTEL CORP"], "INTC")
    assert name_matches("unknown", "INTC", ["INTEL CORP"], "INTC")
    assert not name_matches("unknown", "unknown", ["INTEL CORP"], "INTC")
    assert not name_matches("Co", "", ["INTEL CORP"], "INTC")
