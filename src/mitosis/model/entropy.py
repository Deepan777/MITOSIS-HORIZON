"""Structural entropy H(v) and residual-work tail estimation.

H(v) drives: (a) the M0 plasticity gate, (b) VDE's water-filling replication
(Theorem 4), (c) the fragment-vocabulary sharpness report in EO (M2).

Residual work W(v) tail index drives RAC's admission control (heavy-tailed
subtree cost means naive mean-based admission under-provisions the tail).
"""
from __future__ import annotations

from collections import Counter
from math import log2

import numpy as np


def shannon_entropy_bits(counts: Counter) -> float:
    """H(v) = -sum p_i log2 p_i over an empirical child-multiset distribution.
    Returns 0.0 for a degenerate (single-outcome or empty) distribution —
    i.e. a perfectly predictable expansion, the H1-failure case for M0.
    """
    total = sum(counts.values())
    if total == 0:
        return 0.0
    h = 0.0
    for c in counts.values():
        if c == 0:
            continue
        p = c / total
        h -= p * log2(p)
    return h


def hill_tail_index(samples: np.ndarray, k_frac: float = 0.1) -> float:
    """Hill estimator for the tail index of W(v) (residual work). Smaller
    index => heavier tail. Uses the top k_frac order statistics.

    alpha_hat = ( (1/k) * sum_{i=1}^{k} log(X_(n-i+1) / X_(n-k)) )^{-1}

    Returns np.inf if there are too few samples or no variation (tail
    estimation is meaningless / undefined) rather than fabricating a number.
    """
    x = np.sort(np.asarray(samples, dtype=float))
    x = x[x > 0]
    n = len(x)
    k = max(int(np.ceil(k_frac * n)), 2)
    if n < 10 or k >= n:
        return float("inf")
    top = x[-k:]
    threshold = x[-k - 1]
    if threshold <= 0:
        return float("inf")
    logs = np.log(top / threshold)
    mean_log = float(np.mean(logs))
    if mean_log <= 0:
        return float("inf")
    return 1.0 / mean_log


def is_heavy_tailed(tail_index: float, cutoff: float = 2.0) -> bool:
    """Convention used throughout this repo: tail index < 2 => infinite-variance
    regime => mean-based capacity planning is unsound; RAC must use the
    fitted tail, not a sample mean.
    """
    return tail_index < cutoff
