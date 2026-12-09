"""A vectorized weekly deal simulator (SYNTHETIC).

One row is one opportunity (or one replica of an opportunity's state, for roll-forward runs).
Each weekly step does, in order:

1. Decision at Monday 09:00 New York: the logged rep policy draws one of five actions (or a
   forced action is applied), with its probability recorded. The action takes effect.
2. Real public shocks: an 8-K Item 5.02 that became public during the week may remove the
   deal's sponsor; the rep records the change in the CRM after a lag.
3. Loss hazards by reason (taxonomy DRAFT v0.1), raised by deal signals and by real 8-K and
   XBRL events at their real known_at.
4. Stage advance (from Negotiation, an advance is a win).
5. CloseDate pushes when the date passes, and "slipped out of period" 120 days after the
   first CloseDate.
6. Organic contact and sponsor changes.

The same step function generates the ledger and computes simulator truth, so the truth is
the generator's own behavior, not a separate model of it.
"""

from __future__ import annotations

import numpy as np

from backcast.generator.config import GeneratorConfig
from backcast.generator.exogenous import Exogenous
from backcast.taxonomy import PROPOSAL, SOLUTION

A_MT, A_BR, A_BC, A_MAP, A_NO = range(5)
N_ACTIONS = 5
OPEN, WON, LOST, SLIPPED, OPEN_AT_HORIZON = range(5)
NONE = -1
BIG = 10**9
NEGOTIATION = 4

STATE_KEYS = (
    "acct",
    "health",
    "comp",
    "tool",
    "created_day",
    "created_week",
    "stage",
    "stage_day",
    "contacts",
    "sponsor",
    "mapp",
    "pushes",
    "close_day",
    "init_close_day",
    "amount",
    "status",
    "reason",
    "end_day",
    "sponsor_lost_day",
    "contacts_at_loss",
    "notice_day",
    "premature",
    "bc_until",
    "boost_until",
    "boost_mag",
)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def logit(p: np.ndarray) -> np.ndarray:
    return np.log(p / (1.0 - p))


def init_state(
    acct: np.ndarray,
    health: np.ndarray,
    comp: np.ndarray,
    tool: np.ndarray,
    created_day: np.ndarray,
    created_week: np.ndarray,
    cfg: GeneratorConfig,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    hz = cfg.hazards
    n = len(acct)
    cycle = rng.lognormal(np.log(hz.cycle_median_days), hz.cycle_sigma, n)
    amount = np.round(rng.lognormal(np.log(hz.amount_median), hz.amount_sigma, n), -3)
    amount = np.maximum(amount, 5000.0)
    p_sp = np.clip(hz.initial_sponsor + hz.initial_sponsor_health * health, 0.05, 0.95)
    sponsor = rng.random(n) < p_sp
    contacts = 1 + rng.poisson(hz.initial_contacts_mean, n)
    close = created_day + np.round(cycle).astype(np.int64)
    return {
        "acct": acct.astype(np.int64),
        "health": health.astype(float),
        "comp": comp.astype(bool),
        "tool": tool.astype(bool),
        "created_day": created_day.astype(np.int64),
        "created_week": created_week.astype(np.int64),
        "stage": np.zeros(n, dtype=np.int64),
        "stage_day": created_day.astype(np.int64),
        "contacts": contacts.astype(np.int64),
        "sponsor": sponsor,
        "mapp": np.zeros(n, dtype=bool),
        "pushes": np.zeros(n, dtype=np.int64),
        "close_day": close,
        "init_close_day": close.copy(),
        "amount": amount,
        "status": np.full(n, OPEN, dtype=np.int64),
        "reason": np.full(n, NONE, dtype=np.int64),
        "end_day": np.full(n, NONE, dtype=np.int64),
        "sponsor_lost_day": np.full(n, NONE, dtype=np.int64),
        "contacts_at_loss": np.zeros(n, dtype=np.int64),
        "notice_day": np.full(n, NONE, dtype=np.int64),
        "premature": np.zeros(n, dtype=bool),
        "bc_until": np.full(n, NONE, dtype=np.int64),
        "boost_until": np.full((n, 4), NONE, dtype=np.int64),
        "boost_mag": np.zeros((n, 4), dtype=float),
    }


def take(st: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    """Copy of the state for the given rows (repeats allowed, for replicas)."""
    return {k: v[idx].copy() for k, v in st.items()}


def logging_probs(
    st: dict[str, np.ndarray], budget_known: np.ndarray, cfg: GeneratorConfig
) -> np.ndarray:
    """Action probabilities of the logged rep policy (rows sum to 1)."""
    n = st["stage"].shape[0]
    if cfg.logging_policy == "uniform":
        return np.full((n, N_ACTIONS), 1.0 / N_ACTIONS)
    if cfg.logging_policy != "rep":
        raise ValueError(f"unknown logging policy {cfg.logging_policy!r}")
    stage, sponsor, mapp = st["stage"], st["sponsor"], st["mapp"]
    lg = np.zeros((n, N_ACTIONS))
    lg[:, A_NO] = 1.0
    lg[:, A_MT] = -0.3 + 1.0 * ~sponsor + 0.5 * (st["contacts"] <= 2)
    lg[:, A_BR] = -0.6 + 0.5 * (stage >= SOLUTION)
    lg[:, A_BC] = -0.9 + 0.8 * ((stage == SOLUTION) | (stage == PROPOSAL)) + 0.6 * budget_known
    lg[:, A_MAP] = -1.2 + 1.3 * ((stage >= PROPOSAL) & ~mapp)
    # The confounding dial: reps act more often on deals that are already healthy.
    lg[:, :A_NO] += cfg.confounding_dial * cfg.dial_strength * st["health"][:, None]
    lg -= lg.max(axis=1, keepdims=True)
    p = np.exp(lg)
    p /= p.sum(axis=1, keepdims=True)
    return (1.0 - cfg.epsilon) * p + cfg.epsilon / N_ACTIONS


def _categorical(u: np.ndarray, weights: np.ndarray) -> np.ndarray:
    cum = np.cumsum(weights, axis=1)
    target = u * cum[:, -1]
    return np.minimum((target[:, None] >= cum).sum(axis=1), weights.shape[1] - 1)


def step(
    st: dict[str, np.ndarray],
    week: np.ndarray | int,
    ex: Exogenous,
    cfg: GeneratorConfig,
    rng: np.random.Generator,
    forced: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Advance every row by one week. Mutates st and returns what happened, per row."""
    hz, ef = cfg.hazards, cfg.effects
    n = st["stage"].shape[0]
    wk = np.broadcast_to(np.asarray(week, dtype=np.int64), (n,))
    t = ex.mondays[wk]
    acct = st["acct"]
    active = (st["status"] == OPEN) & (st["created_week"] < wk)

    # Draws, always the same count and order so a run is reproducible from its seed.
    u_act = rng.random(n)
    u_mt_c, u_mt_s, d_mt = rng.random(n), rng.random(n), rng.integers(1, 7, n)
    u_map, d_map = rng.random(n), rng.integers(1, 7, n)
    u_shock = rng.random(n)
    lag = rng.integers(hz.notice_lag_days[0], hz.notice_lag_days[1] + 1, n)
    u_loss, u_reason, d_loss = rng.random(n), rng.random(n), rng.integers(0, 7, n)
    u_adv, d_adv = rng.random(n), rng.integers(0, 7, n)
    d_push = rng.integers(hz.push_days[0], hz.push_days[1] + 1, n)
    u_cut = rng.random(n)
    cut_f = rng.uniform(hz.push_amount_cut[0], hz.push_amount_cut[1], n)
    u_oc, d_oc = rng.random(n), rng.integers(0, 7, n)
    u_os, d_os = rng.random(n), rng.integers(0, 7, n)

    # 1. Decision.
    probs = logging_probs(st, ex.budget_known[acct, wk], cfg)
    sampled = _categorical(u_act, probs)
    action = sampled if forced is None else np.where(forced >= 0, forced, sampled)
    action = np.where(active, action, NONE)

    mt = action == A_MT
    mt_day = t + d_mt
    mt_contact = mt & (u_mt_c < ef.mt_contact_prob)
    st["contacts"] = st["contacts"] + mt_contact
    restore = mt_contact & ~st["sponsor"] & (u_mt_s < ef.mt_sponsor_restore_prob)
    restore_day = np.maximum(mt_day, st["notice_day"] + 1)
    st["sponsor"] = st["sponsor"] | restore
    _boost(st, 0, mt, t + ef.boost_days, ef.mt_advance)

    br = action == A_BR
    _boost(st, 1, br, t + ef.boost_days, ef.br_advance)
    st["premature"] = st["premature"] | (br & ~st["sponsor"] & (st["stage"] < PROPOSAL))

    bc = action == A_BC
    st["bc_until"] = np.where(bc, t + ef.bc_days, st["bc_until"])
    mid = (st["stage"] == SOLUTION) | (st["stage"] == PROPOSAL)
    _boost(st, 2, bc & mid, t + ef.boost_days, ef.bc_advance_mid)

    mp = action == A_MAP
    map_set = mp & (st["stage"] >= SOLUTION) & ~st["mapp"] & (u_map < ef.map_set_prob)
    st["mapp"] = st["mapp"] | map_set
    _boost(st, 3, mp, t + ef.boost_days, ef.map_advance)

    # 2. Officer change at the account (real 8-K Item 5.02, at its real known_at).
    sd = ex.shock_day[acct, wk]
    shock = active & (sd >= 0) & st["sponsor"] & (u_shock < hz.sponsor_shock_prob)
    st["sponsor"] = st["sponsor"] & ~shock
    st["sponsor_lost_day"] = np.where(shock, sd, st["sponsor_lost_day"])
    st["contacts_at_loss"] = np.where(shock, st["contacts"], st["contacts_at_loss"])
    notice = sd + lag
    st["notice_day"] = np.where(shock, notice, st["notice_day"])
    restore = restore & ~shock

    # 3. Loss hazards by reason.
    stage = st["stage"]
    unanswered = (
        (st["sponsor_lost_day"] >= 0)
        & (t - st["sponsor_lost_day"] <= hz.unanswered_days)
        & (st["contacts"] <= st["contacts_at_loss"])
        & ~st["sponsor"]
    )
    h_sp = (
        hz.sponsor_base
        + hz.sponsor_absent * (~st["sponsor"] & (stage >= SOLUTION))
        + hz.sponsor_unanswered * unanswered
    )
    bev = ex.budget_hazard[acct, wk]
    rev = ex.rev_hazard[acct, wk]
    bc_on = t < st["bc_until"]
    b_mult = np.where(bc_on, np.where(bev, ef.bc_budget_mult_event, ef.bc_budget_mult_other), 1.0)
    h_bu = (hz.budget_base + hz.budget_event * bev + hz.budget_revenue * rev) * b_mult
    h_co = hz.competitor_base + hz.competitor_present * st["comp"]
    stall_weeks = np.clip((t - st["stage_day"] - hz.stall_after_days) / 7.0, 0.0, None)
    h_nd = (
        hz.no_decision_base
        + hz.no_decision_no_plan * ((stage >= PROPOSAL) & ~st["mapp"])
        + hz.no_decision_stall_per_week * stall_weeks
    )
    h_ts = hz.timing_per_push * st["pushes"]
    haz = np.stack([h_sp, h_bu, h_co, h_nd, h_ts], axis=1)
    mult = np.exp(-hz.loss_health * st["health"] - cfg.tool_effect * st["tool"])
    mult = mult * np.where(st["premature"], ef.br_premature_loss_mult, 1.0)
    haz = np.clip(haz * mult[:, None], 0.0, 0.5)
    p_loss = 1.0 - np.prod(1.0 - haz, axis=1)
    lost = active & (u_loss < p_loss)
    reason = _categorical(u_reason, haz)
    loss_day = t + d_loss

    # 4. Advance.
    boost = (st["boost_mag"] * (t[:, None] < st["boost_until"])).sum(axis=1)
    base = np.asarray(hz.base_advance)[stage]
    lo = (
        logit(base)
        + hz.adv_offset
        + hz.adv_health * st["health"]
        + hz.adv_sponsor * st["sponsor"]
        + hz.adv_plan_late * (st["mapp"] & (stage >= PROPOSAL))
        + hz.adv_per_contact * np.minimum(st["contacts"], hz.adv_contacts_cap)
        + boost
        + cfg.tool_effect * st["tool"]
    )
    adv = active & ~lost & (u_adv < sigmoid(lo))
    adv_day = t + d_adv

    # 5. Slipped out of period, wins, and pushes.
    slip_day = np.maximum(st["init_close_day"] + hz.slip_after_days, t)
    slip_now = active & ~lost & (slip_day <= t + 6)
    adv = adv & ~(slip_now & (adv_day >= slip_day))
    win = adv & (stage == NEGOTIATION)
    stage_adv = adv & (stage < NEGOTIATION)
    slipped = slip_now & ~win
    terminal = lost | win | slipped
    end_day = np.full(n, NONE, dtype=np.int64)
    end_day = np.where(lost, loss_day, end_day)
    end_day = np.where(win, adv_day, end_day)
    end_day = np.where(slipped, slip_day, end_day)

    close_before = st["close_day"].copy()
    due = active & (close_before + 1 <= t + 6)
    push_day = np.maximum(close_before + 1, t)
    push = due & ~(terminal & (end_day <= push_day))
    new_close = np.maximum(close_before, push_day) + d_push
    amount_before = st["amount"].copy()
    cut = push & (u_cut < hz.push_amount_cut_prob)
    st["amount"] = np.where(
        cut, np.maximum(np.round(amount_before * cut_f, -3), 5000.0), amount_before
    )
    st["close_day"] = np.where(push, new_close, close_before)
    st["pushes"] = st["pushes"] + push

    st["stage"] = stage + stage_adv
    st["stage_day"] = np.where(stage_adv, adv_day, st["stage_day"])
    st["status"] = np.where(
        lost, LOST, np.where(win, WON, np.where(slipped, SLIPPED, st["status"]))
    )
    st["reason"] = np.where(lost, reason, st["reason"])
    st["end_day"] = np.where(terminal, end_day, st["end_day"])

    # 6. Organic signals while the deal is open.
    alive_until = np.where(terminal, end_day, BIG)
    oc_day = t + d_oc
    org_c = active & (u_oc < hz.organic_contact_prob) & (oc_day < alive_until)
    st["contacts"] = st["contacts"] + org_c
    os_day = np.maximum(t + d_os, st["notice_day"] + 1)
    org_s = (
        active
        & ~st["sponsor"]
        & (st["contacts"] >= 3)
        & (u_os < hz.organic_sponsor_prob)
        & (os_day < alive_until)
        & ~shock
    )
    st["sponsor"] = st["sponsor"] | org_s

    return {
        "active": active,
        "t": t,
        "action": action,
        "probs": probs,
        "contact_mt_day": np.where(mt_contact, mt_day, NONE),
        "contact_org_day": np.where(org_c, oc_day, NONE),
        "sponsor_true_day": np.where(restore, restore_day, np.where(org_s, os_day, NONE)),
        "sponsor_false_day": np.where(shock, notice, NONE),
        "map_day": np.where(map_set, t + d_map, NONE),
        "stage_adv_day": np.where(stage_adv, adv_day, NONE),
        "new_stage": st["stage"].copy(),
        "progress_day": np.where(stage_adv | win, adv_day, NONE),
        "terminal": terminal,
        "status": st["status"].copy(),
        "end_day": end_day,
        "reason": np.where(lost, reason, NONE),
        "push_day": np.where(push, push_day, NONE),
        "close_before": close_before,
        "close_after": st["close_day"].copy(),
        "amount_before": amount_before,
        "amount_after": st["amount"].copy(),
    }


def _boost(
    st: dict[str, np.ndarray], k: int, mask: np.ndarray, until: np.ndarray, mag: float
) -> None:
    st["boost_until"][:, k] = np.where(mask, until, st["boost_until"][:, k])
    st["boost_mag"][:, k] = np.where(mask, mag, st["boost_mag"][:, k])
