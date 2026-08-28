#!/usr/bin/env python3
"""Statistical analysis of the headline comparison, over the EXISTING raw data.

This runs no experiment. It reads experiments/e6_ablations/raw_results.json --
already produced, already committed -- and applies the project's own tested
statistical machinery from analysis/stats.py to it.

WHY THIS EXISTS. Bootstrap confidence intervals, Mann-Whitney U, Cliff's delta
and Holm-Bonferroni were implemented and applied in e1 and e2 but never to the
headline comparison, which reported bare medians. A reviewer is entitled to ask
whether a 2.54x median over 9 seeds is distinguishable from noise, and "we did
not test" is a weaker answer than a test that already had the data to run on.

THE COMPARISON THAT MATTERS is HORIZON against Belady's MIN, not against the
structure-oblivious baseline. Beating an ordinary cache is unsurprising;
beating the provably optimal eviction policy is the claim that localises the
mechanism outside the eviction decision space, so that is the contrast tested.

Seeds are PAIRED: the same workflow sample and substrate seed drives every
scheduler in a regime. Mann-Whitney U is nonetheless used rather than a paired
t-test because makespan distributions here are skewed by setup-cost quantisation
and there is no basis for assuming normality at n=9.

MULTIPLICITY. Three regimes are tested, so p-values are corrected with
Holm-Bonferroni across the family.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from analysis.manifest import write_manifest
from analysis.stats import (
    bootstrap_median_ci, cliffs_delta, holm_bonferroni, mann_whitney_u,
)

OUT = Path(__file__).resolve().parent
BASELINE = "structure_oblivious_lru"
CONTRAST = "belady_oracle"
METHOD = "horizon"


def makespans(rows, regime, scheduler):
    """Makespans ordered by seed, so arrays across schedulers stay aligned."""
    sel = [r for r in rows if r["regime"] == regime and r["scheduler"] == scheduler]
    return np.array([r["makespan"] for r in sorted(sel, key=lambda r: r["seed"])])


def main() -> None:
    data = json.loads((OUT / "raw_results.json").read_text())
    rows, regimes = data["rows"], data["regimes"]

    results, p_raw = [], {}
    for reg in regimes:
        name, ratio = reg["name"], reg["ratio"]
        base = makespans(rows, name, BASELINE)
        horiz = makespans(rows, name, METHOD)
        bel = makespans(rows, name, CONTRAST)
        if len(base) == 0 or len(horiz) == 0:
            continue

        # Per-seed speedup ratios. Paired by construction, so the bootstrap is
        # over the ratio distribution rather than over two independent medians.
        sp_h = base / horiz
        sp_b = base / bel
        ci_h = bootstrap_median_ci(sp_h, n_boot=10000, alpha=0.05, seed=0)
        ci_b = bootstrap_median_ci(sp_b, n_boot=10000, alpha=0.05, seed=0)

        # The decisive test: is HORIZON's makespan distribution separated from
        # the optimal-eviction policy's?
        p = mann_whitney_u(horiz, bel)
        d = cliffs_delta(horiz, bel)
        p_raw[name] = p

        results.append({
            "regime": name, "zeta_over_p_bar": ratio, "n_seeds": int(len(sp_h)),
            "horizon_speedup_median": float(np.median(sp_h)),
            "horizon_speedup_ci95": [ci_h.lo, ci_h.hi],
            "belady_speedup_median": float(np.median(sp_b)),
            "belady_speedup_ci95": [ci_b.lo, ci_b.hi],
            "ci_disjoint_from_belady": bool(ci_h.lo > ci_b.hi),
            "mannwhitney_p_horizon_vs_belady": p,
            "cliffs_delta_horizon_vs_belady": d,
        })

    decisions = holm_bonferroni(p_raw, alpha=0.05)
    for r in results:
        r["significant_holm_bonferroni_a05"] = bool(decisions.get(r["regime"], False))

    print(f"{'regime':<15}{'rho':>6}{'HORIZON (95% CI)':>26}{'Belady (95% CI)':>24}"
          f"{'p':>10}{'delta':>8}  Holm")
    for r in results:
        h = f"{r['horizon_speedup_median']:.2f} [{r['horizon_speedup_ci95'][0]:.2f},{r['horizon_speedup_ci95'][1]:.2f}]"
        b = f"{r['belady_speedup_median']:.2f} [{r['belady_speedup_ci95'][0]:.2f},{r['belady_speedup_ci95'][1]:.2f}]"
        print(f"{r['regime']:<15}{r['zeta_over_p_bar']:>6}{h:>26}{b:>24}"
              f"{r['mannwhitney_p_horizon_vs_belady']:>10.4f}"
              f"{r['cliffs_delta_horizon_vs_belady']:>8.2f}"
              f"  {'YES' if r['significant_holm_bonferroni_a05'] else 'no'}")

    print("\nInterpretation notes (written into the JSON, not inferred later):")
    print("  - Cliff's delta of -1.0 means every HORIZON run had a lower makespan")
    print("    than every Belady run in that regime: complete separation.")
    print("  - Non-overlapping 95% CIs on the speedup ratios are a stronger")
    print("    statement than the p-value alone at n=9.")

    payload = {
        "note": ("Statistical analysis of existing raw_results.json. No experiment "
                 "was run. Seeds are paired across schedulers within a regime."),
        "test": "Mann-Whitney U, HORIZON vs Belady MIN makespans",
        "multiplicity_correction": "Holm-Bonferroni across the three regimes, alpha=0.05",
        "ci_method": "bootstrap over per-seed speedup ratios, 10000 resamples, alpha=0.05",
        "caveat": ("n=9 seeds per cell. Cliff's delta is reported alongside p because "
                   "a p-value at this sample size is a weak summary on its own."),
        "results": results,
    }
    (OUT / "significance.json").write_text(json.dumps(payload, indent=1))
    print(f"\nwrote {OUT / 'significance.json'}")
    write_manifest(OUT, experiment="e6_significance",
                   filename="manifest_significance.json",
                   params={"test": "mann_whitney_u", "correction": "holm_bonferroni",
                           "alpha": 0.05, "n_boot": 10000,
                           "contrast": f"{METHOD} vs {CONTRAST}"})


if __name__ == "__main__":
    main()
