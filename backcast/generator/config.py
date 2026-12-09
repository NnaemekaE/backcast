"""Generator configuration. Every number here is an ASSUMPTION, documented in DATA_CARD.md.

Three groups:
- Hazards: how deals advance, slip, and die, before any rep action.
- Effects: the hidden truth table, what each action does in each context. Policies never
  read it; the scorers use it only through simulation (the "simulator truth").
- GeneratorConfig: size, seed, the logged rep policy, the confounding dial, and the
  tool-exposure switch.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from dataclasses import dataclass, field

import pandas as pd

from backcast.calendar import CREATED_TO, HORIZON, SIM_START

DEFAULT_SEED = 20240101


@dataclass(frozen=True)
class Hazards:
    # Weekly probability of advancing one stage (Qualification .. Negotiation; from
    # Negotiation an advance is a win), before modifiers on the log-odds scale.
    base_advance: tuple[float, ...] = (0.10, 0.09, 0.08, 0.07, 0.08)
    adv_offset: float = -0.4
    adv_health: float = 0.5
    adv_sponsor: float = 0.3
    adv_plan_late: float = 0.4  # mutual action plan at Proposal or later
    adv_per_contact: float = 0.08
    adv_contacts_cap: int = 6

    # Weekly loss hazards by reason (taxonomy DRAFT v0.1), multiplied by exp(-loss_health *
    # health) and by the briefing penalty when it applies.
    loss_health: float = 0.4
    sponsor_base: float = 0.002
    sponsor_absent: float = 0.010  # no sponsor at Solution or later
    sponsor_unanswered: float = 0.030  # sponsor lost to an officer change, no new contact
    unanswered_days: int = 56
    budget_base: float = 0.002
    budget_event: float = 0.015  # Item 1.01, 2.01 or 2.05 known in the last 90 days
    budget_revenue: float = 0.008  # revenue decline known
    competitor_base: float = 0.003
    competitor_present: float = 0.008  # hidden: no signal shows a competitor
    competitor_prob: float = 0.3
    no_decision_base: float = 0.002
    no_decision_no_plan: float = 0.006  # Proposal or later without a mutual action plan
    no_decision_stall_per_week: float = 0.0006
    stall_after_days: int = 56
    timing_per_push: float = 0.004

    # Officer change (8-K Item 5.02): chance the deal's sponsor is affected, and how long the
    # rep takes to record it in the CRM.
    sponsor_shock_prob: float = 0.4
    notice_lag_days: tuple[int, int] = (2, 10)

    organic_contact_prob: float = 0.05
    organic_sponsor_prob: float = 0.02  # needs three or more contacts

    push_days: tuple[int, int] = (21, 63)
    push_amount_cut_prob: float = 0.3
    push_amount_cut: tuple[float, float] = (0.85, 1.0)
    slip_after_days: int = 120  # still open this long after the first CloseDate

    cycle_median_days: float = 150.0
    cycle_sigma: float = 0.35
    amount_median: float = 120_000.0
    amount_sigma: float = 0.8
    initial_sponsor: float = 0.5
    initial_sponsor_health: float = 0.1
    initial_contacts_mean: float = 1.0


@dataclass(frozen=True)
class Effects:
    """The hidden truth table: what each action does, by context."""

    boost_days: int = 28
    mt_contact_prob: float = 0.6
    mt_sponsor_restore_prob: float = 0.5
    mt_advance: float = 0.1
    br_advance: float = 0.6
    br_premature_loss_mult: float = 1.6  # sponsor absent and stage before Proposal
    bc_days: int = 56
    bc_budget_mult_event: float = 0.35
    bc_budget_mult_other: float = 0.8
    bc_advance_mid: float = 0.3  # Solution or Proposal
    map_set_prob: float = 0.6  # Solution or later, no plan yet
    map_advance: float = 0.2

    def table(self) -> pd.DataFrame:
        rows = [
            (
                "multi_thread_new_executive",
                "always",
                "new contact engaged (probability)",
                self.mt_contact_prob,
                0,
            ),
            (
                "multi_thread_new_executive",
                "sponsor absent",
                "sponsor restored (probability)",
                self.mt_sponsor_restore_prob,
                0,
            ),
            (
                "multi_thread_new_executive",
                "always",
                "advance log-odds",
                self.mt_advance,
                self.boost_days,
            ),
            (
                "send_executive_briefing",
                "always",
                "advance log-odds",
                self.br_advance,
                self.boost_days,
            ),
            (
                "send_executive_briefing",
                "sponsor absent and stage before Proposal",
                "loss hazard multiplier until close",
                self.br_premature_loss_mult,
                -1,
            ),
            (
                "propose_business_case",
                "budget or priority event known in last 90 days",
                "budget hazard multiplier",
                self.bc_budget_mult_event,
                self.bc_days,
            ),
            (
                "propose_business_case",
                "otherwise",
                "budget hazard multiplier",
                self.bc_budget_mult_other,
                self.bc_days,
            ),
            (
                "propose_business_case",
                "stage Solution or Proposal",
                "advance log-odds",
                self.bc_advance_mid,
                self.boost_days,
            ),
            (
                "agree_mutual_action_plan",
                "stage Solution or later and no plan",
                "plan agreed (probability)",
                self.map_set_prob,
                0,
            ),
            (
                "agree_mutual_action_plan",
                "always",
                "advance log-odds",
                self.map_advance,
                self.boost_days,
            ),
            ("no_action", "always", "none", 0.0, 0),
        ]
        df = pd.DataFrame(rows, columns=["action", "context", "effect", "value", "duration_days"])
        df["is_synthetic"] = True
        return df


@dataclass(frozen=True)
class GeneratorConfig:
    seed: int = DEFAULT_SEED
    n_opportunities: int = 300
    created_from: dt.date = SIM_START
    created_to: dt.date = CREATED_TO
    horizon: dt.date = HORIZON

    # The logged rep policy: "rep" (context-dependent, confounded by the dial) or "uniform"
    # (every action with probability 1/5, used to test the estimators).
    logging_policy: str = "rep"
    # How much more often reps act on deals that are already healthy. 0 = no confounding.
    confounding_dial: float = 0.5
    dial_strength: float = 1.2  # log-odds of acting per unit of latent health at dial 1
    epsilon: float = 0.05  # floor: every action keeps at least epsilon / 5 probability

    # The tool-exposure switch. Accounts are "touched" by a tool; with the switch off the
    # tool's true effect is exactly zero.
    tool_exposure_switch: bool = True
    tool_effect_logodds: float = 0.25
    tool_dial_strength: float = 1.5  # reps use the tool more on healthier accounts

    hazards: Hazards = field(default_factory=Hazards)
    effects: Effects = field(default_factory=Effects)

    @property
    def tool_effect(self) -> float:
        return self.tool_effect_logodds if self.tool_exposure_switch else 0.0

    def with_(self, **changes: object) -> GeneratorConfig:
        return dataclasses.replace(self, **changes)

    def summary(self) -> dict:
        """Top-level parameters (without the hazard and effect tables) for provenance."""
        out = {}
        for f in dataclasses.fields(self):
            if f.name in ("hazards", "effects"):
                continue
            v = getattr(self, f.name)
            out[f.name] = v.isoformat() if isinstance(v, dt.date) else v
        return out
