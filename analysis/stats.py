"""Statistical protocol shared by every experiment: bootstrap CIs,
Holm-Bonferroni correction, Cliff's delta effect size. >= 10 seeds per
configuration is enforced by callers (experiments/*), not here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BootstrapCI:
    median: float
    lo: float
    hi: float
    n: int


def bootstrap_median_ci(samples: np.ndarray, n_boot: int = 5000, alpha: float = 0.05, seed: int = 0) -> BootstrapCI:
    x = np.asarray(samples, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return BootstrapCI(median=float("nan"), lo=float("nan"), hi=float("nan"), n=0)
    rng = np.random.default_rng(seed)
    boot_medians = np.array([
        np.median(rng.choice(x, size=len(x), replace=True)) for _ in range(n_boot)
    ])
    lo, hi = np.percentile(boot_medians, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return BootstrapCI(median=float(np.median(x)), lo=float(lo), hi=float(hi), n=len(x))


def holm_bonferroni(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, bool]:
    """Returns {label: reject_null} after Holm-Bonferroni step-down correction."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    reject: dict[str, bool] = {}
    still_rejecting = True
    for i, (label, p) in enumerate(items):
        threshold = alpha / (m - i)
        if still_rejecting and p <= threshold:
            reject[label] = True
        else:
            still_rejecting = False
            reject[label] = False
    return reject


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Effect size in [-1, 1]. |delta| < 0.147 negligible, < 0.33 small,
    < 0.474 medium, else large (Romano et al. thresholds).
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n_a, n_b = len(a), len(b)
    if n_a == 0 or n_b == 0:
        return float("nan")
    gt = sum(1 for x in a for y in b if x > y)
    lt = sum(1 for x in a for y in b if x < y)
    return (gt - lt) / (n_a * n_b)


def mann_whitney_u(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided p-value via scipy, thin wrapper so callers don't import scipy
    directly (keeps the statistical protocol in one place).
    """
    from scipy.stats import mannwhitneyu

    if len(a) == 0 or len(b) == 0:
        return float("nan")
    _, p = mannwhitneyu(a, b, alternative="two-sided")
    return float(p)


def holm_adjusted_p(p_values: dict[str, float]) -> dict[str, float]:
    """Holm step-down ADJUSTED p-values (not decisions).

    The adjusted value for the i-th smallest raw p (1-indexed) is
        min(1, max_{j<=i} (m - j + 1) * p_(j)),
    i.e. the running maximum enforces monotonicity so that an adjusted p is
    never smaller than that of a more significant hypothesis in the family.
    Rejecting every hypothesis whose adjusted p <= alpha is exactly equivalent
    to the step-down decision procedure in holm_bonferroni().
    """
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running = 0.0
    for i, (label, p) in enumerate(items):
        running = max(running, (m - i) * float(p))
        out[label] = min(1.0, running)
    return out
