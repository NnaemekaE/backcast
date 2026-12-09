"""Interval estimates.

- Advice estimates (ratios of per-decision sums) use a cluster bootstrap: resampling is by
  deal, because decisions on one deal are not independent. Seeds are fixed so every interval
  is reproducible.
- Warning rates are proportions of deals, one Bernoulli value per deal, so they use the Wilson
  score interval. A percentile bootstrap of 0/1 values collapses to a zero-width interval at
  0 of n or n of n and runs short near the edges; Wilson stays honest there (11 of 11 gives
  about 74% to 100%, not 100% to 100%).
"""

from __future__ import annotations

import math

import numpy as np

DEFAULT_B = 2000
ALPHA = 0.05
Z95 = 1.959963984540054


def cluster_counts(n_clusters: int, seed: int, b: int = DEFAULT_B) -> np.ndarray:
    """(b, n_clusters) multiplicities: how often each cluster is drawn in each replicate."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=b)


def ratio_ci(
    num: np.ndarray, den: np.ndarray, counts: np.ndarray, alpha: float = ALPHA
) -> tuple[float, float, float]:
    """(estimate, low, high) for sum(num) / sum(den), with per-cluster sums and multiplicities."""
    est = float(num.sum() / den.sum()) if den.sum() else float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = (counts @ num) / (counts @ den)
    reps = reps[np.isfinite(reps)]
    if reps.size == 0:
        return est, float("nan"), float("nan")
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return est, float(lo), float(hi)


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for k successes in n independent trials (95% by default).

    At k = 0 the low end is exactly 0 and at k = n the high end is exactly 1.
    """
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    lo = 0.0 if k == 0 else max(0.0, c - h)
    hi = 1.0 if k == n else min(1.0, c + h)
    return (float(lo), float(hi))
