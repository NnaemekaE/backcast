"""Shared vocabulary: loss taxonomy DRAFT v0.1, the action list DRAFT v0.1, and stages.

The taxonomy and the action list are drafts offered for correction by sales leaders. See
docs/adr/003-loss-taxonomy-v0.1.md.
"""

from __future__ import annotations

TAXONOMY_VERSION = "DRAFT v0.1"

# Loss reasons (codes are stable; labels are for display).
LOSS_REASONS: dict[str, str] = {
    "sponsor_left_or_absent": "Sponsor left or absent",
    "budget_or_priority_shift": "Budget or priority shift",
    "competitor": "Competitor",
    "no_decision": "No decision",
    "timing_slip": "Timing slip",
}
LOSS_CODES: tuple[str, ...] = tuple(LOSS_REASONS)

# A deal that slipped out of the period is graded against this flag.
SLIP_EXPECTED_FLAG = "timing_slip"

ACTIONS: dict[str, str] = {
    "multi_thread_new_executive": "Multi-thread to a new executive",
    "send_executive_briefing": "Send an executive briefing",
    "propose_business_case": "Propose a business case",
    "agree_mutual_action_plan": "Agree a mutual action plan",
    "no_action": "No action",
}
ACTION_CODES: tuple[str, ...] = tuple(ACTIONS)
NO_ACTION = "no_action"

# Stage ladder of the SYNTHETIC seller. Probability and forecast category follow common CRM
# defaults; the forecast category at Proposal can be raised to Commit by the rep.
STAGES: tuple[str, ...] = ("Qualification", "Discovery", "Solution", "Proposal", "Negotiation")
STAGE_PROBABILITY: tuple[int, ...] = (10, 20, 40, 60, 80)
CLOSED_WON, CLOSED_LOST = "Closed Won", "Closed Lost"
PROPOSAL = STAGES.index("Proposal")
SOLUTION = STAGES.index("Solution")

FORECAST_CATEGORIES: tuple[str, ...] = ("Commit", "Best Case", "Pipeline")

OUTCOME_WON = "closed_won"
OUTCOME_LOST = "closed_lost"
OUTCOME_SLIPPED = "slipped_out_of_period"
OUTCOME_OPEN = "open_at_horizon"


def stage_index(name: str) -> int:
    """Index of an open stage; -1 for closed or unknown stages."""
    try:
        return STAGES.index(name)
    except ValueError:
        return -1


def expected_flag(outcome: str, loss_reason: str | None) -> str | None:
    """The taxonomy code a warning must match for this outcome (None for won or open deals)."""
    if outcome == OUTCOME_LOST:
        return loss_reason
    if outcome == OUTCOME_SLIPPED:
        return SLIP_EXPECTED_FLAG
    return None
