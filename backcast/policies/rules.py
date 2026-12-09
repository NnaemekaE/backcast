"""Policy (b): transparent rules, including absence rules.

Each rule reads only snapshot features and cites the facts it used. The absence rules flag
what did not happen: no new contact after an officer change, no mutual action plan at
Proposal, no sponsor late in the cycle.

Limit, published: the generator raises hazards on the same kinds of signals these rules read,
so the generator favors this policy. The rules are a scorekeeper's reference, not a claim
about what works on real deals.
"""

from __future__ import annotations

import pandas as pd

from backcast.policies.base import POLICY_COLUMNS, ordered
from backcast.taxonomy import CLOSED_LOST, CLOSED_WON, PROPOSAL

STALL_DAYS = 70
MIN_PUSHES = 2

RULES: tuple[tuple[str, str, str], ...] = (
    (
        "R1a",
        "sponsor_left_or_absent",
        "Officer change at the account (8-K Item 5.02) known in the last 90 days, and no new "
        "contact engaged within 14 days of it",
    ),
    ("R1b", "sponsor_left_or_absent", "Proposal or later with no executive sponsor"),
    ("R2a", "no_decision", "Proposal or later with no mutual action plan"),
    ("R2b", "no_decision", f"{STALL_DAYS} or more days in the current stage"),
    ("R3", "timing_slip", f"{MIN_PUSHES} or more CloseDate pushes"),
    (
        "R4a",
        "budget_or_priority_shift",
        "8-K Item 1.01, 2.01, or 2.05 at the account known in the last 90 days",
    ),
    (
        "R4b",
        "budget_or_priority_shift",
        "Revenue down 5% or more year over year in the most recent reported period",
    ),
)

# When several flags fire, the action answers the first in this order.
ACTION_FOR: tuple[tuple[str, str], ...] = (
    ("sponsor_left_or_absent", "multi_thread_new_executive"),
    ("no_decision", "agree_mutual_action_plan"),
    ("budget_or_priority_shift", "propose_business_case"),
    ("timing_slip", "agree_mutual_action_plan"),
)


def _fired(f: pd.Series) -> dict[str, list[str]]:
    """Rule id -> cited fact ids, for one feature row."""
    out: dict[str, list[str]] = {}
    if f.get("stage_name") in (CLOSED_WON, CLOSED_LOST):
        return out  # a closed deal is not a decision point; never flag it
    late = f["stage"] >= PROPOSAL
    if f["officer_unanswered"] and f["officer_fact"]:
        out["R1a"] = [f["officer_fact"]] + ([f["contacts_fact"]] if f["contacts_fact"] else [])
    if late and not f["sponsor"] and f["sponsor_fact"]:
        out["R1b"] = [f["stage_fact"], f["sponsor_fact"]]
    if late and not f["plan"] and f["plan_fact"]:
        out["R2a"] = [f["stage_fact"], f["plan_fact"]]
    if f["stage"] >= 0 and f["days_in_stage"] >= STALL_DAYS and f["stage_fact"]:
        out["R2b"] = [f["stage_fact"]]
    if f["pushes"] >= MIN_PUSHES and f["push_facts"]:
        out["R3"] = list(f["push_facts"])
    if f["budget_fact"]:
        out["R4a"] = [f["budget_fact"]]
    if f["revenue_decline"] and f["revenue_fact"]:
        out["R4b"] = [f["revenue_fact"]] + (
            [f["revenue_prior_fact"]] if f["revenue_prior_fact"] else []
        )
    return out


def decide(features: pd.DataFrame) -> pd.DataFrame:
    code_of = {rid: code for rid, code, _ in RULES}
    rows = []
    for _, f in features.iterrows():
        fired = _fired(f)
        facts: dict[str, list[str]] = {}
        for rid, cited in fired.items():
            lst = facts.setdefault(code_of[rid], [])
            lst.extend(c for c in cited if c not in lst)
        flags = ordered(facts)
        action = "no_action"
        for code, act in ACTION_FOR:
            if code in facts:
                action = act
                break
        cited = sorted({c for v in facts.values() for c in v})
        rows.append(
            {
                "flags": flags,
                "flag_facts": facts,
                "action": action,
                "cited": cited,
                "rules_fired": sorted(fired),
            }
        )
    out = pd.DataFrame(rows, columns=[*POLICY_COLUMNS, "rules_fired"])
    return out.reset_index(drop=True)
