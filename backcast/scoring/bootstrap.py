"""Bootstrap intervals. Resampling is by deal (cluster), because decisions on one deal are not
independent. Seeds are fixed so every interval is reproducible.
"""

from __future__ import annotations

import numpy as np

DEFAULT_B = 2000
ALPHA = 0.05


def mean_ci(
    x: np.ndarray, seed: int, b: int = DEFAULT_B, alpha: float = ALPHA
) -> tuple[float, float, float]:
    """(estimate, low, high) for the mean of per-deal values, percentile bootstrap."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(b, x.size))
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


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


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval, used only as a cross-check in tests."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))
