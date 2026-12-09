"""The advice score: would following this policy's advice have helped? Gradable only because
the SYNTHETIC rep policy logged the probability of every action it took.

Per-decision reward (ADR-002): a stage advance or win within 30 days, with no CloseDate push
and no loss in that window. For a deterministic target policy pi:

- naive:  mean reward over decisions where the rep happened to do what pi recommends
          (the touched-versus-untouched comparison; associational).
- IPS:    mean of 1[a = pi(x)] / p(a | x) * r.
- SNIPS:  the same, self-normalized by the sum of weights.
- DR:     mean of q_hat(x, pi(x)) + 1[a = pi(x)] / p(a | x) * (r - q_hat(x, a)), with a
          reward model q_hat cross-fitted on two folds of deals.

Each sits beside the simulator truth (generator/truth.py). Effective sample size is
(sum w)^2 / sum w^2. When overlap is thin the panel prints "inconclusive" instead of an
estimate. Intervals are cluster bootstraps over deals.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from backcast.scoring.bootstrap import cluster_counts, ratio_ci
from backcast.taxonomy import ACTION_CODES

MIN_ESS = 100.0  # ASSUMPTION: below this effective sample size, print "inconclusive"
MIN_MATCHES = 30  # ASSUMPTION: or fewer logged decisions that agree with the policy
SMOOTH = 5.0  # pseudo-count toward the action mean in the reward model


def cells(features: pd.DataFrame) -> np.ndarray:
    return (
        features["stage"].astype(str)
        + "|"
        + features["sponsor"].astype(int).astype(str)
        + "|"
        + features["plan"].astype(int).astype(str)
        + "|"
        + (features["budget_fact"].notna() | features["revenue_decline"]).astype(int).astype(str)
    ).to_numpy()


def fold_of(opps: pd.Series) -> np.ndarray:
    return np.array(
        [int(hashlib.sha256(o.encode()).hexdigest(), 16) % 2 for o in opps], dtype=np.int64
    )


def reward_model(
    cell: np.ndarray, action: np.ndarray, r: np.ndarray, folds: np.ndarray
) -> np.ndarray:
    """Cross-fitted q_hat(x, a) for every decision and every action: shape (n, 5)."""
    n = len(r)
    q = np.zeros((n, len(ACTION_CODES)))
    for f in (0, 1):
        train = folds != f
        tr = pd.DataFrame({"c": cell[train], "a": action[train], "r": r[train]})
        a_mean = tr.groupby("a")["r"].mean()
        g = tr.groupby(["c", "a"])["r"].agg(["sum", "size"])
        test = np.flatnonzero(folds == f)
        for j in range(len(ACTION_CODES)):
            prior = float(a_mean.get(j, tr["r"].mean()))
            keys = list(zip(cell[test], np.full(test.size, j), strict=True))
            s = np.array([g["sum"].get(k, 0.0) for k in keys])
            m = np.array([g["size"].get(k, 0) for k in keys])
            q[test, j] = (s + SMOOTH * prior) / (m + SMOOTH)
    return q


def estimate(
    r: np.ndarray,
    logged: np.ndarray,
    propensity: np.ndarray,
    target: np.ndarray,
    q_hat: np.ndarray,
    clusters: np.ndarray,
    seed: int,
) -> dict:
    """All four estimates for one deterministic target policy, with cluster bootstrap CIs."""
    n = len(r)
    match = (logged == target).astype(float)
    w = match / propensity
    dr_terms = q_hat[np.arange(n), target] + w * (r - q_hat[np.arange(n), logged])
    uniq, inv = np.unique(clusters, return_inverse=True)
    k = len(uniq)

    def by_cluster(x: np.ndarray) -> np.ndarray:
        return np.bincount(inv, weights=x, minlength=k)

    counts = cluster_counts(k, seed)
    ones = by_cluster(np.ones(n))
    out = {
        "naive": ratio_ci(by_cluster(match * r), by_cluster(match), counts),
        "ips": ratio_ci(by_cluster(w * r), ones, counts),
        "snips": ratio_ci(by_cluster(w * r), by_cluster(w), counts),
        "dr": ratio_ci(by_cluster(dr_terms), ones, counts),
    }
    ess = float(w.sum() ** 2 / (w**2).sum()) if w.sum() > 0 else 0.0
    n_match = int(match.sum())
    res = {key: {"est": v[0], "lo": v[1], "hi": v[2]} for key, v in out.items()}
    res.update(
        n=n,
        n_match=n_match,
        ess=ess,
        inconclusive=bool(ess < MIN_ESS or n_match < MIN_MATCHES),
    )
    return res


def contrast(
    r: np.ndarray,
    logged: np.ndarray,
    propensity_target: np.ndarray,
    propensity_none: np.ndarray,
    target: np.ndarray,
    q_hat: np.ndarray,
    clusters: np.ndarray,
    seed: int,
    none: int,
) -> dict:
    """Lift of the recommended action over no action, on decisions where the policy says act.

    naive: mean reward where the rep did the recommended action minus mean reward where the
    rep did nothing (touched versus untouched). IPS and DR estimate the same contrast with the
    logged probabilities. Truth is computed separately from the simulator.
    """
    m = target != none
    n = len(r)
    i = np.arange(n)
    did = (logged == target) & m
    idle = (logged == none) & m
    w1 = did / propensity_target
    w0 = idle / propensity_none
    ips_terms = (w1 - w0) * r
    dr_terms = (
        (q_hat[i, target] - q_hat[i, none])
        + w1 * (r - q_hat[i, target])
        - w0 * (r - q_hat[i, none])
    ) * m
    uniq, inv = np.unique(clusters, return_inverse=True)
    k = len(uniq)

    def bc(x: np.ndarray) -> np.ndarray:
        return np.bincount(inv, weights=x.astype(float), minlength=k)

    counts = cluster_counts(k, seed)
    a_num, a_den, b_num, b_den = bc(did * r), bc(did), bc(idle * r), bc(idle)
    est_naive = a_num.sum() / a_den.sum() - b_num.sum() / b_den.sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = (counts @ a_num) / (counts @ a_den) - (counts @ b_num) / (counts @ b_den)
    reps = reps[np.isfinite(reps)]
    lo, hi = np.quantile(reps, [0.025, 0.975])
    ips = ratio_ci(bc(ips_terms), bc(m), counts)
    dr = ratio_ci(bc(dr_terms), bc(m), counts)
    w = w1 + w0
    ess = float(w.sum() ** 2 / (w**2).sum()) if w.sum() > 0 else 0.0
    return {
        "naive": {"est": float(est_naive), "lo": float(lo), "hi": float(hi)},
        "ips": {"est": ips[0], "lo": ips[1], "hi": ips[2]},
        "dr": {"est": dr[0], "lo": dr[1], "hi": dr[2]},
        "n": int(m.sum()),
        "n_did": int(did.sum()),
        "n_idle": int(idle.sum()),
        "ess": ess,
        "inconclusive": bool(ess < MIN_ESS or did.sum() < MIN_MATCHES or idle.sum() < MIN_MATCHES),
    }


def action_indices(actions: pd.Series | np.ndarray) -> np.ndarray:
    pos = {a: i for i, a in enumerate(ACTION_CODES)}
    return np.array([pos[a] for a in actions], dtype=np.int64)
