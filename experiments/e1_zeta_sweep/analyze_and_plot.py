"""Aggregate raw_results.json with bootstrap CIs and render the competitive-
ratio landscape figure (paper Fig. 3). Honest framing: this validates the
QUALITATIVE claim of Theorem 1 (competitive ratio grows monotonically and
unboundedly in both k and zeta/p_bar) using a heuristic LRU+round-robin
baseline, NOT the literal tight constant from the adversarial proof
construction -- that distinction is stated in the figure caption, not
smoothed over.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import matplotlib.pyplot as plt

from analysis.plotting import apply_paper_style, SERIES_MITOSIS, SERIES_BASELINE, SERIES_AQUA, GRID_GRAY
from analysis.stats import bootstrap_median_ci

OUT_DIR = Path(__file__).resolve().parent
K_COLORS = {2: SERIES_MITOSIS, 3: SERIES_BASELINE, 5: SERIES_AQUA}


def main() -> None:
    data = json.loads((OUT_DIR / "raw_results.json").read_text())
    rows = data["rows"]
    ratios = data["ratios"]
    k_values = data["k_values"]

    apply_paper_style()
    fig, ax = plt.subplots(figsize=(6.4, 5.0))

    summary = {}
    for k in k_values:
        meds, los, his = [], [], []
        for ratio in ratios:
            vals = np.array([r["competitive_ratio"] for r in rows if r["k"] == k and r["target_ratio"] == ratio])
            ci = bootstrap_median_ci(vals, n_boot=3000, seed=0)
            meds.append(ci.median); los.append(ci.lo); his.append(ci.hi)
            summary.setdefault(k, []).append({"ratio": ratio, "median": ci.median, "lo": ci.lo, "hi": ci.hi, "n": ci.n})
        color = K_COLORS[k]
        ax.plot(ratios, meds, marker="o", color=color, label=f"k = {k}", markersize=5)
        ax.fill_between(ratios, los, his, color=color, alpha=0.15, linewidth=0)

    ax.set_xscale("log")
    ax.set_xlabel(r"$\zeta / \bar{p}$  (setup cost / mean service time)")
    ax.set_ylabel("competitive ratio  (ALG makespan / OPT-proxy makespan)")
    ax.set_title("Structure-oblivious scheduling degrades as $\\zeta/\\bar{p}$ grows\n"
                  "(Theorem 1: qualitative validation, LRU+round-robin baseline)", fontsize=10)
    ax.axhline(1.0, color=GRID_GRAY, linewidth=1.0, linestyle=":")
    ax.legend(title="model classes", loc="upper left")
    fig.subplots_adjust(bottom=0.30)
    fig.text(0.5, 0.02,
              "Shaded bands: bootstrap 95% CI, 15 seeds/point. OPT is a constructive prewarm-all\n"
              "proxy (upper bound on true offline optimum), not the literal adversarial worst case --\n"
              "curve shape (monotonic, unbounded, increasing in k), not the fitted constant, is the claim.",
              ha="center", fontsize=7.5, color="#52514e")

    fig_path = OUT_DIR / "fig_zeta_sweep.png"
    fig.savefig(fig_path, bbox_inches=None)
    print(f"Wrote {fig_path}")

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

    # Honest qualitative checks -- printed, not silently assumed:
    print("\nQualitative checks (Theorem 1):")
    for i in range(len(ratios) - 1):
        for k in k_values:
            m0 = summary[k][i]["median"]; m1 = summary[k][i + 1]["median"]
            ok = m1 >= m0
            print(f"  k={k}: ratio {ratios[i]}->{ratios[i+1]}: {m0:.2f} -> {m1:.2f}  monotonic={'OK' if ok else 'VIOLATED'}")
    for ratio_idx, ratio in enumerate(ratios):
        ks_sorted = sorted(k_values)
        meds = [summary[k][ratio_idx]["median"] for k in ks_sorted]
        ok = all(meds[i] <= meds[i + 1] for i in range(len(meds) - 1))
        print(f"  zeta/p_bar={ratio}: medians by k={dict(zip(ks_sorted, [round(m,2) for m in meds]))} "
              f"monotonic-in-k={'OK' if ok else 'VIOLATED'}")


if __name__ == "__main__":
    main()
