"""Off-policy estimators: closed-form checks, the inconclusive rule, uniform logging."""

from __future__ import annotations

import numpy as np
import pytest

from backcast.generator.config import GeneratorConfig
from backcast.generator.truth import q_values
from backcast.pipeline import advice_for, advice_inputs, build_run
from backcast.scoring.advice import MIN_ESS, contrast, estimate
from backcast.scoring.bootstrap import mean_ci, wilson


def _bandit(n: int, seed: int, p_log: np.ndarray, means: np.ndarray):
    rng = np.random.default_rng(seed)
    logged = rng.choice(len(means), size=n, p=p_log)
    r = (rng.random(n) < means[logged]).astype(float)
    prop = p_log[logged]
    clusters = np.arange(n)
    return logged, r, prop, clusters


def test_ips_snips_dr_recover_a_known_bandit_value() -> None:
    means = np.array([0.2, 0.5, 0.8, 0.4, 0.3])
    p_log = np.array([0.4, 0.3, 0.1, 0.1, 0.1])
    logged, r, prop, clusters = _bandit(20000, 1, p_log, means)
    target = np.full(len(r), 2)  # always action 2: true value 0.8
    q_hat = np.tile(means * 0.0 + r.mean(), (len(r), 1))  # a poor reward model
    est = estimate(r, logged, prop, target, q_hat, clusters, seed=0)
    for key in ("ips", "snips", "dr"):
        assert est[key]["lo"] <= 0.8 <= est[key]["hi"], key
    # Naive is fine here: logging does not depend on context, so there is no confounding.
    assert abs(est["naive"]["est"] - 0.8) < 0.03


def test_inconclusive_when_overlap_is_thin() -> None:
    means = np.array([0.2, 0.5, 0.8, 0.4, 0.3])
    p_log = np.array([0.96, 0.01, 0.001, 0.019, 0.01])
    logged, r, prop, clusters = _bandit(3000, 2, p_log, means)
    target = np.full(len(r), 2)
    q_hat = np.zeros((len(r), 5))
    est = estimate(r, logged, prop, target, q_hat, clusters, seed=0)
    assert est["ess"] < MIN_ESS
    assert est["inconclusive"]


def test_contrast_on_a_known_bandit() -> None:
    means = np.array([0.2, 0.5, 0.8, 0.4, 0.3])
    p_log = np.full(5, 0.2)
    logged, r, prop, clusters = _bandit(20000, 3, p_log, means)
    target = np.full(len(r), 2)
    none = 4
    q_hat = np.zeros((len(r), 5))
    c = contrast(
        r,
        logged,
        np.full(len(r), 0.2),
        np.full(len(r), 0.2),
        target,
        q_hat,
        clusters,
        seed=0,
        none=none,
    )
    for key in ("naive", "ips", "dr"):
        assert c[key]["lo"] <= 0.5 <= c[key]["hi"], key
    assert not c["inconclusive"]


def test_bootstrap_interval_is_close_to_wilson() -> None:
    x = np.r_[np.ones(36), np.zeros(65)]
    est, lo, hi = mean_ci(x, seed=0)
    wl, wh = wilson(36, 101)
    assert est == pytest.approx(36 / 101)
    assert abs(lo - wl) < 0.03 and abs(hi - wh) < 0.03


@pytest.fixture(scope="module")
def uniform(pub):
    run = build_run(GeneratorConfig(logging_policy="uniform"), pub)
    return run, q_values(run.led, k=32)


@pytest.mark.parametrize("policy", ["rules", "naive"])
def test_ips_recovers_truth_under_uniform_logging(uniform, policy) -> None:
    run, q = uniform
    a = advice_for(run, q, advice_inputs(run), policy, seed=0)
    truth = a["value_truth"]["est"]
    ips = a["value"]["ips"]
    assert ips["lo"] <= truth <= ips["hi"], (ips, truth)
    assert a["value"]["dr"]["lo"] <= truth <= a["value"]["dr"]["hi"]
    assert not a["value"]["inconclusive"]


def test_logged_policy_truth_matches_logged_rewards(ledger) -> None:
    q = q_values(ledger, k=16)
    al = ledger.action_log
    from backcast.generator.truth import policy_truth
    from backcast.taxonomy import ACTION_CODES

    probs = al[[f"p_{a}" for a in ACTION_CODES]].to_numpy()
    v, se = policy_truth(q, probs)
    do = ledger.decision_outcomes
    observed = do.loc[~do["censored"], "reward_stage_advance_30d"].mean()
    assert abs(v - observed) < 0.03
