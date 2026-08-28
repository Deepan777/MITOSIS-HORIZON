#!/usr/bin/env python3
"""Regenerates the M7 hardware cross-check figure from raw_results.json
(CLAUDE.md rule 9 -- no manual figure edits).

WHAT THIS FIGURE IS FOR, and it is not a speedup plot. Every other performance
result in this project comes from `sim/engine.py`. The question a cross-check
has to answer is whether that instrument agrees with hardware, so the figure
of merit is the DISCREPANCY between predicted and measured, not the size of
the win.

  (a) predicted vs measured speedup, per sequence, against the identity line.
      Points on the line mean the makespan model describes what real
      Kubernetes did. Points above it mean the simulator is optimistic, which
      is the direction that would make the paper's headline unsafe -- so the
      panel is annotated to say which side is which rather than leaving a
      reader to work out the sign.

  (b) the measured zeta distribution on real hardware, with median, p90 and
      max marked. It is included because it explains the scatter in (a): a
      single slow provisioning dominates one sequence's ratio, and a reader
      who sees only panel (a) would read infrastructure variance as model
      error.

Excluded sequences (a completion failed in either arm) are absent from both
panels and their count is stated in the caption -- see THREATS #14 for why
including them once produced an apparent 3.37x that was purely a broken
baseline.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

OUT = Path(__file__).resolve().parent


def main() -> None:
    data = json.loads((OUT / "raw_results.json").read_text())
    v = data["verdict"]
    rows = [r for r in data["rows"] if r.get("valid") and "sim" in r]
    if not rows:
        print("no valid sequences with a simulator comparison -- nothing to plot")
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analysis.plotting import (
        GRID_GRAY, ORACLE_GRAY, SERIES_BASELINE, SERIES_MITOSIS, apply_paper_style,
    )
    apply_paper_style()

    meas = np.array([r["measured_speedup"] for r in rows])
    pred = np.array([r["sim"]["sim_speedup"] for r in rows])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))

    # -- (a) fidelity --------------------------------------------------------
    lo = float(min(meas.min(), pred.min())) * 0.9
    hi = float(max(meas.max(), pred.max())) * 1.1
    ax1.plot([lo, hi], [lo, hi], linestyle="--", color=ORACLE_GRAY, linewidth=1.4,
             label="identity line (predicted = measured)")
    ax1.scatter(meas, pred, s=52, color=SERIES_MITOSIS, zorder=3,
                label=f"sequence (n={len(rows)})")
    for r, m, p in zip(rows, meas, pred):
        ax1.annotate(str(r["seq_index"]), (m, p), fontsize=7, color=ORACLE_GRAY,
                     textcoords="offset points", xytext=(5, 4))

    # Neutral labels for the two sides of the identity line. Placed in the
    # upper-RIGHT and lower-RIGHT dead space: the upper-left is where the
    # legend sits, and an earlier version overlapped it.
    ax1.annotate("model over-prediction",
                 (lo + (hi - lo) * 0.74, hi - (hi - lo) * 0.12), fontsize=8,
                 color=SERIES_BASELINE, ha="center", va="top")
    ax1.annotate("model under-prediction",
                 (hi - (hi - lo) * 0.24, lo + (hi - lo) * 0.08), fontsize=8,
                 color=ORACLE_GRAY, ha="center", va="bottom")

    ax1.set_xlim(lo, hi)
    ax1.set_ylim(lo, hi)
    ax1.set_xlabel("measured speedup on real Kubernetes")
    ax1.set_ylabel("speedup predicted by the makespan model")
    ax1.set_title(f"(a) Makespan-model fidelity "
                  f"(median |rel. error| {v['median_abs_rel_error'] * 100:.0f}%)")
    ax1.legend(fontsize=8, loc="upper left")

    # -- (b) the zeta distribution that explains the scatter -----------------
    zetas = np.array([z for r in data["rows"] for arm in ("reactive", "horizon")
                      for z in r[arm]["zetas_s"]])
    ax2.hist(zetas, bins=24, color=SERIES_MITOSIS, alpha=0.75)
    for val, lab, col in ((v["zeta_median_s"], "median", ORACLE_GRAY),
                          (v.get("zeta_p90_s"), "p90", SERIES_BASELINE),
                          (v["zeta_max_s"], "max", SERIES_BASELINE)):
        if val is None:
            continue
        ax2.axvline(val, color=col, linestyle="--", linewidth=1.4)
        ax2.annotate(f"{lab} {val:.0f}s", (val, ax2.get_ylim()[1] * 0.92),
                     fontsize=8, color=col, rotation=90, ha="right", va="top")
    ax2.set_xlabel("provisioning-path " + r"$\zeta$" + " (s): Pod create to Ready")
    ax2.set_ylabel("count")
    ax2.set_title(f"(b) Measured " + r"$\zeta$" + f" on hardware (n={len(zetas)})")
    ax2.grid(axis="x", color=GRID_GRAY, linewidth=0.5)

    excl = v.get("n_sequences_excluded", 0)
    sub = (f"Hardware cross-check at measured "
           rf"$\zeta/\bar{{p}}$ = {v['measured_zeta_over_p_bar']:.1f}"
           f"  |  {v['n_runs']} runs over {v['n_sequences_valid']} valid sequences")
    if excl:
        sub += f"  |  {excl} excluded (a completion failed)"
    fig.suptitle(sub, fontsize=10.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig_hw_crosscheck.png", dpi=200)
    print(f"wrote {OUT / 'fig_hw_crosscheck.png'}")

    summary = {
        "n_runs": v["n_runs"],
        "n_sequences_valid": v["n_sequences_valid"],
        "n_sequences_excluded": v["n_sequences_excluded"],
        "measured_zeta_over_p_bar": v["measured_zeta_over_p_bar"],
        "pooled_speedup": v["pooled_speedup"],
        "median_measured_speedup": v["median_measured_speedup"],
        "median_predicted_speedup": v["median_predicted_speedup"],
        "median_abs_rel_error": v["median_abs_rel_error"],
        "simulator_over_predicts": v["simulator_over_predicts"],
        "zeta_median_s": v["zeta_median_s"], "zeta_max_s": v["zeta_max_s"],
        "note": ("Validates the makespan model on a SEQUENTIAL task list, which "
                 "is not the branching workflow e6_ablations simulates. It "
                 "supports the model, not the 2.54x headline directly."),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {OUT / 'summary.json'}")
    print(f"  median |rel err| {v['median_abs_rel_error'] * 100:.1f}%  "
          f"pooled {v['pooled_speedup']:.2f}x  "
          f"excluded {v['n_sequences_excluded']}")


if __name__ == "__main__":
    main()
