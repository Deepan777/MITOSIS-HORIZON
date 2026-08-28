"""Aggregate e2 raw_results.json, check both arms of Theorem 2, render Fig. 7.

Consistency arm: HORIZON/OPT -> ~1 as epsilon -> 0 (checked at epsilon=0).
Robustness arm : HORIZON/OPT never exceeds a small constant multiple of
                  ALG/OPT (the structure-oblivious ratio, computed from the
                  SAME seeds/workflows in this experiment, not cross-referenced
                  from e1) even as epsilon -> 1.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import matplotlib.pyplot as plt

from analysis.plotting import apply_paper_style, SERIES_MITOSIS, SERIES_BASELINE, ORACLE_GRAY, GRID_GRAY
from analysis.stats import bootstrap_median_ci

OUT_DIR = Path(__file__).resolve().parent
DELTA_FOR_MAIN_FIGURE = 0.1


def main() -> None:
    data = json.loads((OUT_DIR / "raw_results.json").read_text())
    rows = data["rows"]
    epsilons = data["epsilons"]

    apply_paper_style()
    fig, ax = plt.subplots(figsize=(6.4, 5.0))

    hz_meds, hz_los, hz_his = [], [], []
    alg_meds = []
    for eps in epsilons:
        subset = [r for r in rows if r["epsilon"] == eps and r["delta"] == DELTA_FOR_MAIN_FIGURE]
        hz = np.array([r["horizon_over_opt"] for r in subset])
        alg = np.array([r["alg_over_opt"] for r in subset])
        ci = bootstrap_median_ci(hz, n_boot=3000, seed=0)
        hz_meds.append(ci.median); hz_los.append(ci.lo); hz_his.append(ci.hi)
        alg_meds.append(float(np.median(alg)))

    ax.plot(epsilons, hz_meds, marker="o", color=SERIES_MITOSIS, label="HORIZON($\\gamma$=0.5) / OPT", markersize=5)
    ax.fill_between(epsilons, hz_los, hz_his, color=SERIES_MITOSIS, alpha=0.15, linewidth=0)
    ax.plot(epsilons, alg_meds, marker="s", color=SERIES_BASELINE, linestyle="--",
            label="structure-oblivious / OPT (robustness ceiling, same seeds)", markersize=5)
    ax.axhline(1.0, color=GRID_GRAY, linewidth=1.0, linestyle=":")

    ax.set_xlabel(r"$\epsilon$  (predictor calibration error)")
    ax.set_ylabel("competitive ratio  (. / OPT-proxy makespan)")
    ax.set_title(r"HORIZON($\gamma$=0.5) degrades gracefully as $\epsilon \to 1$"
                 "\n(Theorem 2: consistency + robustness, $\\delta$=%.2f, $\\zeta/\\bar{p}$=%.0f, k=%d)"
                 % (DELTA_FOR_MAIN_FIGURE, data["fixed_ratio"], data["k"]), fontsize=10)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.subplots_adjust(bottom=0.32)
    fig.text(0.5, 0.02,
              "Shaded band: bootstrap 95% CI, 15 seeds/point. Both series use the SAME\n"
              "sampled workflows per point. 'Robustness ceiling' is the structure-oblivious\n"
              "baseline measured in this experiment, not imported from e1_zeta_sweep.",
              ha="center", fontsize=7.5, color="#52514e")

    fig_path = OUT_DIR / "fig_epsilon_sweep.png"
    fig.savefig(fig_path)
    print(f"Wrote {fig_path}")

    print("\n--- Theorem 2 arm checks (delta=%.2f) ---" % DELTA_FOR_MAIN_FIGURE)
    consistency_ratio_at_zero = hz_meds[epsilons.index(0.0)]
    print(f"Consistency arm: HORIZON/OPT at epsilon=0 is {consistency_ratio_at_zero:.3f} "
          f"({'PASS: close to 1' if consistency_ratio_at_zero < 1.3 else 'CHECK: not close to 1'})")
    hz_at_1 = hz_meds[epsilons.index(1.0)]
    alg_at_1 = alg_meds[epsilons.index(1.0)]
    robustness_factor = hz_at_1 / alg_at_1
    print(f"Robustness arm: HORIZON/OPT at epsilon=1 is {hz_at_1:.3f}, structure-oblivious/OPT is "
          f"{alg_at_1:.3f} -> HORIZON is {robustness_factor:.2f}x the oblivious ceiling "
          f"({'PASS: bounded, not catastrophic' if robustness_factor < 2.0 else 'CHECK: exceeds 2x ceiling'})")

    summary = {
        "delta": DELTA_FOR_MAIN_FIGURE, "epsilons": epsilons,
        "horizon_over_opt_median": hz_meds, "horizon_over_opt_lo": hz_los, "horizon_over_opt_hi": hz_his,
        "alg_over_opt_median": alg_meds,
        "consistency_ratio_at_eps0": consistency_ratio_at_zero,
        "robustness_factor_at_eps1": robustness_factor,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
