#!/usr/bin/env python3
"""Paired statistical analysis of the headline comparison.

Supersedes significance.py, which applied the Mann-Whitney U test. That test
assumes two INDEPENDENT samples, and this design is paired: within a regime,
every scheduler is evaluated on the same sampled workflow under the same seed,
so the k-th HORIZON observation and the k-th Belady observation are the same
workflow scheduled two ways. Treating them as independent discards the pairing
that the design was built to provide and mis-states the null distribution.

WHAT IS TESTED. The paired quantity is the per-seed log makespan ratio
    d_i = log( T_belady,i / T_horizon,i ),
positive when HORIZON finishes sooner. Only its SIGN enters the primary
test; the log ratio is used because the
quantity the paper reports is a scale-free speedup and makespans differ by
orders of magnitude across regimes. It is NOT the log transform that makes
the null symmetric -- that would be a claim about the marginal distribution
of makespans, which is not assumed anywhere here.

THE TEST. The design is a DETERMINISTIC paired comparison: each scheduler is
a deterministic function of the sampled workflow, so nothing is randomly
assigned to arms. The only randomness is which workflows were drawn. That
rules out a randomisation-test justification, and it makes the sharp null
("scheduler assignment changes no workflow's makespan") degenerate, since
under it every d_i would be exactly zero and any nonzero observation would
already falsify it.

The null that actually matters is a POPULATION null: over the distribution of
workflows the two schedulers are equally likely to win, i.e.

    H0:  P(d_i > 0) = 1/2,   d_i independent across workflows.

The exact test matched to that null is the two-sided EXACT SIGN TEST -- the
binomial probability of a split at least as extreme as the observed one. It
assumes only independence across workflows and a continuous d, both of which
the design supplies (workflows are independently sampled per seed).

Two stronger-assumption tests are reported alongside, and only alongside:
  - the exact sign-flip permutation test, which additionally requires each
    d_i to be SYMMETRIC about zero under H0. Symmetry is an assumption about
    the magnitude distribution, not a consequence of the design, and there is
    no reason to expect it here: a scheduler that helps greatly on some
    workflows and not at all on others produces a skewed d.
  - the Wilcoxon signed-rank test, which requires the same symmetry.

The primary p-value is therefore the sign test. Note for the record that this
choice does NOT buy significance: at 9/9 the sign test and the sign-flip test
coincide exactly at the n=9 floor, and at 7/9 the sign test gives 0.1797
against the sign-flip's 0.2266, neither of which is significant. The test was
selected to match the design, and the decisions are identical either way.

EFFECT SIZE. Matched-pairs rank-biserial correlation, which is the paired
analogue of the rank-based effect size and is bounded in [-1, 1]. Cliff's
delta is NOT reported: it is an independent-samples statistic and would be as
inappropriate here as the U test it accompanied.

CONFIDENCE INTERVALS. The bootstrap resamples the nine PAIRED units, so the
pairing is preserved in every resample. Intervals are reported on the speedup
ratio for readability.

No experiment is run. This reads the committed raw_results.json.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from analysis.manifest import write_manifest
from analysis.stats import holm_adjusted_p, holm_bonferroni

OUT = Path(__file__).resolve().parent
BASELINE = "structure_oblivious_lru"
CONTRAST = "belady_oracle"
METHOD = "horizon"
N_BOOT = 10000


def by_seed(rows, regime, scheduler) -> dict[int, float]:
    return {r["seed"]: r["makespan"]
            for r in rows if r["regime"] == regime and r["scheduler"] == scheduler}


def exact_sign_test_p(d: np.ndarray) -> tuple[float, int, int]:
    """Exact two-sided sign test: the primary test (see module docstring).

    Under H0: P(d>0)=1/2, the count of positive pairs is Binomial(n, 1/2).
    Returns (p, n_positive, n_nonzero). Zero differences are dropped, which is
    the standard treatment and is vacuous here (no pair ties).
    """
    nz = d[d != 0]
    n = len(nz)
    if n == 0:
        return 1.0, 0, 0
    k = int(np.sum(nz > 0))
    tail = sum(math.comb(n, j) for j in range(max(k, n - k), n + 1))
    return float(min(1.0, 2 * tail / 2 ** n)), k, n


def exact_sign_flip_p(d: np.ndarray) -> tuple[float, int]:
    """Exact two-sided paired permutation test on the mean of d.

    Enumerates all 2^n sign assignments, which is the exact randomisation
    distribution induced by paired-label exchangeability under the sharp null
    (see module docstring). Returns (p, n_perms). Full enumeration is
    preferable to sampling at this n and removes any Monte Carlo error.
    """
    n = len(d)
    obs = abs(float(np.mean(d)))
    signs = np.array(list(itertools.product([1.0, -1.0], repeat=n)))
    means = np.abs((signs * d).mean(axis=1))
    # >= observed, as an exact permutation p-value must include the observed
    # arrangement itself.
    return float(np.mean(means >= obs - 1e-15)), int(len(signs))


def wilcoxon_signed_rank_p(d: np.ndarray) -> float | None:
    """Two-sided Wilcoxon signed-rank p, exact where SciPy provides it."""
    try:
        from scipy.stats import wilcoxon
    except Exception:
        return None
    nz = d[d != 0]
    if len(nz) == 0:
        return 1.0
    try:
        return float(wilcoxon(nz, alternative="two-sided", mode="exact").pvalue)
    except TypeError:
        return float(wilcoxon(nz, alternative="two-sided").pvalue)
    except Exception:
        return None


def rank_biserial_paired(d: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation.

    (W+ - W-) / sum(W), over signed ranks of |d|. +1 means every pair favours
    HORIZON by the largest margins; 0 means no consistent direction.
    """
    nz = d[d != 0]
    if len(nz) == 0:
        return 0.0
    order = np.argsort(np.abs(nz))
    ranks = np.empty(len(nz), dtype=float)
    ranks[order] = np.arange(1, len(nz) + 1)
    wp = ranks[nz > 0].sum()
    wm = ranks[nz < 0].sum()
    return float((wp - wm) / (wp + wm))


def paired_bootstrap_ci(ratio: np.ndarray, alpha=0.05, seed=0):
    """Percentile CI on the median speedup, resampling PAIRED units."""
    rng = np.random.default_rng(seed)
    n = len(ratio)
    meds = [float(np.median(ratio[rng.integers(0, n, n)])) for _ in range(N_BOOT)]
    return float(np.percentile(meds, 100 * alpha / 2)), float(np.percentile(meds, 100 * (1 - alpha / 2)))


def main() -> None:
    data = json.loads((OUT / "raw_results.json").read_text())
    rows, regimes = data["rows"], data["regimes"]

    results, p_raw = [], {}
    for reg in regimes:
        name, ratio_val = reg["name"], reg["ratio"]
        base = by_seed(rows, name, BASELINE)
        hor = by_seed(rows, name, METHOD)
        bel = by_seed(rows, name, CONTRAST)
        seeds = sorted(set(base) & set(hor) & set(bel))
        if not seeds:
            continue

        b = np.array([base[s] for s in seeds])
        h = np.array([hor[s] for s in seeds])
        m = np.array([bel[s] for s in seeds])

        sp_h = b / h                       # HORIZON speedup vs reference
        sp_b = b / m                       # Belady speedup vs reference
        d = np.log(m / h)                  # paired log ratio, HORIZON vs Belady

        p_sign, n_pos, n_nz = exact_sign_test_p(d)      # primary
        p_exact, n_perm = exact_sign_flip_p(d)          # secondary
        p_wilcox = wilcoxon_signed_rank_p(d)            # secondary
        rb = rank_biserial_paired(d)
        ci_h = paired_bootstrap_ci(sp_h)
        ci_b = paired_bootstrap_ci(sp_b)
        ci_rel = paired_bootstrap_ci(m / h)   # HORIZON relative to Belady

        p_raw[name] = p_sign
        results.append({
            "regime": name, "zeta_over_p_bar": ratio_val,
            "n_pairs": len(seeds), "seeds": seeds,
            "horizon_speedup_median": float(np.median(sp_h)),
            "horizon_speedup_ci95": list(ci_h),
            "belady_speedup_median": float(np.median(sp_b)),
            "belady_speedup_ci95": list(ci_b),
            "horizon_over_belady_median": float(np.median(m / h)),
            "horizon_over_belady_ci95": list(ci_rel),
            "n_pairs_favouring_horizon": int(np.sum(d > 0)),
            "mean_log_ratio": float(np.mean(d)),
            "p_exact_sign_test": p_sign,
            "n_nonzero_pairs": n_nz,
            "p_exact_sign_flip": p_exact,
            "n_permutations": n_perm,
            "p_wilcoxon_signed_rank": p_wilcox,
            "rank_biserial_paired": rb,
        })

    # Report the adjusted p-values themselves, not only the reject/retain
    # decisions: a raw exact p and its multiplicity-adjusted counterpart are
    # different quantities and the manuscript states both.
    decisions = holm_bonferroni(p_raw, alpha=0.05)
    p_adj = holm_adjusted_p(p_raw)
    for r in results:
        reg = r["regime"]
        r["p_holm_adjusted"] = p_adj[reg]
        r["significant_holm_bonferroni_a05"] = bool(decisions.get(reg, False))
        # The two routes to a decision must agree; if they ever diverge the
        # adjustment and the step-down procedure have drifted apart.
        assert (p_adj[reg] <= 0.05) == r["significant_holm_bonferroni_a05"], reg

    print(f"{'regime':<15}{'rho':>6}{'n':>4}{'HOR/Belady [95% CI]':>26}"
          f"{'fav':>6}{'sign_p':>9}{'holm_p':>9}{'flip_p':>9}{'wilcox':>9}"
          f"{'r_rb':>7}  Sig")
    for r in results:
        rel = (f"{r['horizon_over_belady_median']:.2f} "
               f"[{r['horizon_over_belady_ci95'][0]:.2f},{r['horizon_over_belady_ci95'][1]:.2f}]")
        print(f"{r['regime']:<15}{r['zeta_over_p_bar']:>6}{r['n_pairs']:>4}{rel:>26}"
              f"{r['n_pairs_favouring_horizon']:>3}/{r['n_pairs']}"
              f"{r['p_exact_sign_test']:>9.4f}{r['p_holm_adjusted']:>9.4f}"
              f"{r['p_exact_sign_flip']:>9.4f}{r['p_wilcoxon_signed_rank']:>9.4f}"
              f"{r['rank_biserial_paired']:>7.2f}"
              f"  {'YES' if r['significant_holm_bonferroni_a05'] else 'no'}")

    payload = {
        "note": ("Paired analysis of the committed raw_results.json. No experiment "
                 "was run. Supersedes significance.py, which used an "
                 "independent-samples test on a paired design."),
        "design": ("Within a regime, all schedulers are evaluated on the same "
                   "sampled workflow under the same seed; observations are paired "
                   "by seed."),
        "paired_quantity": "log(T_belady / T_horizon) per seed",
        "test": ("PRIMARY: exact two-sided sign test (binomial, p=1/2). Matched to a deterministic paired comparison over independently sampled workflows; assumes only independence across workflows."),
        "secondary_tests": ("exact sign-flip permutation (full 2^n enumeration) and Wilcoxon signed-rank. Both additionally require the paired log ratios to be symmetric about zero under H0, which the design does not supply."),
        "effect_size": "matched-pairs rank-biserial correlation",
        "ci_method": f"percentile bootstrap over paired units, {N_BOOT} resamples",
        "multiplicity_correction": ("Holm-Bonferroni step-down across the three regimes, alpha=0.05. Both the raw exact p and the Holm-ADJUSTED p are reported; they are different quantities."),
        "validity_assumption": ("H0: P(d>0)=1/2 with d independent across workflows. No randomisation-test justification is available because scheduler assignment is deterministic given the workflow; the sharp null is degenerate for the same reason. Switching from the sign-flip test to the sign test does not alter any decision: 9/9 coincides at the n=9 floor and 7/9 is non-significant under both."),
        "superseded": {
            "file": "significance.py",
            "reason": ("Mann-Whitney U assumes independent samples; the design is "
                       "paired by seed. Cliff's delta is likewise an "
                       "independent-samples effect size and is not reported here."),
        },
        "results": results,
    }
    (OUT / "paired_analysis.json").write_text(json.dumps(payload, indent=1))
    print(f"\nwrote {OUT / 'paired_analysis.json'}")
    write_manifest(OUT, experiment="e6_paired_analysis",
                   filename="manifest_paired_analysis.json",
                   params={"test": "exact_sign_flip_permutation",
                           "cross_check": "wilcoxon_signed_rank",
                           "effect_size": "matched_pairs_rank_biserial",
                           "correction": "holm_bonferroni", "alpha": 0.05,
                           "n_boot": N_BOOT, "contrast": f"{METHOD} vs {CONTRAST}"})


if __name__ == "__main__":
    main()
