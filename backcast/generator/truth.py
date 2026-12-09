"""Simulator truth: roll the generator forward from a logged decision state.

q[i, a] is the probability that decision i, had action a been taken, earns the per-decision
reward of ADR-002 (a stage advance or win within 30 days, with no CloseDate push and no loss
in that window), with the logged rep policy acting at later decision points. It is estimated
by Monte Carlo from the exact simulator state, which includes the latent variables no policy
can see. The value of any policy pi on the logged decisions is mean_i sum_a pi(a|i) q[i, a],
which is the quantity IPS, SNIPS, and DR estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from backcast.generator.ledger import Ledger
from backcast.generator.sim import LOST, N_ACTIONS, NONE, OPEN, WON, step, take

REWARD_DAYS = 30
STEPS_FOR_REWARD = 5  # weeks t .. t+4 cover days t .. t+34


@dataclass
class QTable:
    q: np.ndarray  # (n_decisions, 5); NaN for censored decisions
    se: np.ndarray  # Monte Carlo standard error per cell
    k: int
    eligible: np.ndarray  # bool, decisions whose reward window ends before the horizon


def q_values(ledger: Ledger, k: int = 48, seed: int | None = None, chunk: int = 300) -> QTable:
    ex, cfg = ledger.exo, ledger.cfg
    n = len(ledger.action_log)
    eligible = ~ledger.decision_outcomes["censored"].to_numpy()
    q = np.full((n, N_ACTIONS), np.nan)
    se = np.full((n, N_ACTIONS), np.nan)
    rng = np.random.default_rng([cfg.seed if seed is None else seed, 2])
    idx_all = np.flatnonzero(eligible)
    for start in range(0, idx_all.size, chunk):
        idx = idx_all[start : start + chunk]
        m = idx.size
        st0 = take(ledger.decision_states, idx)
        reps = np.repeat(np.arange(m), N_ACTIONS * k)
        st = take(st0, reps)
        forced = np.tile(np.repeat(np.arange(N_ACTIONS), k), m)
        wk0 = ledger.decision_weeks[idx][reps]
        t0 = ex.mondays[wk0]
        hi = t0 + REWARD_DAYS - 1
        first = np.full(reps.size, NONE, dtype=np.int64)
        pushed = np.zeros(reps.size, dtype=bool)
        lost = np.zeros(reps.size, dtype=bool)
        for s in range(STEPS_FOR_REWARD):
            out = step(st, wk0 + s, ex, cfg, rng, forced=forced if s == 0 else None)
            pdays = out["progress_day"]
            first = np.where((first == NONE) & (pdays != NONE), pdays, first)
            pushed |= (out["push_day"] != NONE) & (out["push_day"] <= hi)
            lost |= out["terminal"] & (out["status"] == LOST) & (out["end_day"] <= hi)
        r = ((first != NONE) & (first <= hi) & ~pushed & ~lost).reshape(m, N_ACTIONS, k)
        q[idx] = r.mean(axis=2)
        se[idx] = r.std(axis=2, ddof=1) / np.sqrt(k)
    return QTable(q=q, se=se, k=k, eligible=eligible)


def win_values(
    ledger: Ledger, idx: np.ndarray, k: int = 24, seed: int | None = None, max_weeks: int = 130
) -> np.ndarray:
    """P(deal is eventually won | action a at decision i), logged policy afterwards.

    Runs past the horizon on padded weeks with no public events, so every deal resolves.
    """
    ex, cfg = ledger.exo, ledger.cfg
    rng = np.random.default_rng([cfg.seed if seed is None else seed, 3])
    m = idx.size
    st = take(take(ledger.decision_states, idx), np.repeat(np.arange(m), N_ACTIONS * k))
    forced = np.tile(np.repeat(np.arange(N_ACTIONS), k), m)
    wk0 = ledger.decision_weeks[idx][np.repeat(np.arange(m), N_ACTIONS * k)]
    last_week = len(ex.mondays) - 1
    for s in range(max_weeks):
        wk = np.minimum(wk0 + s, last_week)
        step(st, wk, ex, cfg, rng, forced=forced if s == 0 else None)
        if not (st["status"] == OPEN).any():
            break
    won = (st["status"] == WON).reshape(m, N_ACTIONS, k)
    return won.mean(axis=2)


def policy_truth(q: QTable, pi: np.ndarray) -> tuple[float, float]:
    """True value (and Monte Carlo standard error) of a policy on the eligible decisions.

    pi is (n, 5) action probabilities, or (n,) action indices for a deterministic policy.
    """
    probs = _as_probs(pi, q.q.shape[0])
    e = q.eligible
    v = (probs[e] * q.q[e]).sum(axis=1)
    var = ((probs[e] ** 2) * (q.se[e] ** 2)).sum(axis=1)
    return float(v.mean()), float(np.sqrt(var.sum()) / e.sum())


def _as_probs(pi: np.ndarray, n: int) -> np.ndarray:
    pi = np.asarray(pi)
    if pi.ndim == 2:
        return pi
    out = np.zeros((n, N_ACTIONS))
    out[np.arange(n), pi] = 1.0
    return out
