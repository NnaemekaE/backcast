"""Policies (a) and (b): evidence validity, absence rules, and no peeking at outcomes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backcast.policies import naive, rules
from backcast.policies.base import evidence_validity, fact_known_at_index
from backcast.taxonomy import (
    ACTION_CODES,
    LOSS_CODES,
    OUTCOME_LOST,
    OUTCOME_SLIPPED,
    OUTCOME_WON,
)


def test_every_citation_was_knowable(run) -> None:
    led = run.led
    known = fact_known_at_index(led.stage_history, led.signals, run.pub, "known_at")
    for name in ("rules", "naive"):
        valid, total = evidence_validity(run.recs[name], led.action_log["decision_time"], known)
        assert total > 0 and valid == total, name


def test_outputs_use_the_taxonomy(run) -> None:
    for recs in run.recs.values():
        assert recs["action"].isin(ACTION_CODES).all()
        assert all(set(f) <= set(LOSS_CODES) for f in recs["flags"])
        assert all(
            set(ff) == set(f) for f, ff in zip(recs["flags"], recs["flag_facts"], strict=True)
        )


def _feature_row(**kw) -> pd.DataFrame:
    base = {
        "stage": 3,
        "stage_name": "Proposal",
        "stage_fact": "sh_x#StageName",
        "forecast_category": "Best Case",
        "days_in_stage": 5.0,
        "pushes": 0,
        "push_facts": [],
        "contacts": 3,
        "contacts_fact": "sg_c",
        "sponsor": True,
        "sponsor_fact": "sg_s",
        "plan": True,
        "plan_fact": "sg_p",
        "officer_fact": None,
        "officer_days": float("nan"),
        "officer_unanswered": False,
        "budget_fact": None,
        "budget_item": None,
        "budget_days": float("nan"),
        "revenue_decline": False,
        "revenue_yoy": float("nan"),
        "revenue_fact": None,
        "revenue_prior_fact": None,
    }
    base.update(kw)
    return pd.DataFrame([base])


def test_absence_rules_fire() -> None:
    assert rules.decide(_feature_row())["flags"][0] == []
    r = rules.decide(_feature_row(plan=False))
    assert r["flags"][0] == ["no_decision"] and r["rules_fired"][0] == ["R2a"]
    r = rules.decide(_feature_row(officer_fact="ev_1", officer_days=20.0, officer_unanswered=True))
    assert "R1a" in r["rules_fired"][0]
    assert r["action"][0] == "multi_thread_new_executive"
    r = rules.decide(_feature_row(pushes=2, push_facts=["sh_a#CloseDate", "sh_b#CloseDate"]))
    assert r["flags"][0] == ["timing_slip"]


def _flip_outcomes_after(deals: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    """Every outcome recorded after t, reversed: wins become losses and losses become wins."""
    out = deals.copy()
    later = pd.to_datetime(out["outcome_at"], utc=True) > t
    won = out["outcome"] == OUTCOME_WON
    out.loc[later & won, ["outcome", "loss_reason"]] = [OUTCOME_LOST, "competitor"]
    out.loc[later & ~won & out["outcome"].isin([OUTCOME_LOST, OUTCOME_SLIPPED]), "outcome"] = (
        OUTCOME_WON
    )
    out.loc[later & (out["outcome"] == OUTCOME_WON), "loss_reason"] = None
    return out


def test_naive_policy_never_reads_future_outcomes(run) -> None:
    """Per decision: reversing every outcome recorded after a row's own t changes nothing at
    or before that t, even when later decision times sit in the same batch."""
    led = run.led
    al = led.action_log
    t_all = pd.to_datetime(al["decision_time"], utc=True)
    uniq = np.sort(t_all.unique())
    picks = [uniq[int(q * (len(uniq) - 1))] for q in (0.25, 0.4, 0.55, 0.7, 0.85)]
    sample = al.index[t_all.isin(picks).to_numpy()]
    feats = run.feats.loc[sample]
    times = al.loc[sample, "decision_time"]
    t_rows = pd.to_datetime(times, utc=True).to_numpy()
    base = naive.decide(feats, times, run.feats, al, led.deals)
    checked = 0
    for t_k in picks[:-1]:
        flipped = naive.decide(feats, times, run.feats, al, _flip_outcomes_after(led.deals, t_k))
        upto = t_rows <= t_k
        assert base["action"][upto].tolist() == flipped["action"][upto].tolist(), t_k
        assert base["flags"][upto].tolist() == flipped["flags"][upto].tolist(), t_k
        # The flip is strong enough to matter: rows after t_k do change.
        assert (base["action"][~upto] != flipped["action"][~upto]).any()
        checked += int(upto.sum())
    assert checked > 100
