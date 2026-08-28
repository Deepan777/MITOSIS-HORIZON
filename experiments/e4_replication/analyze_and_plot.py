#!/usr/bin/env python3
"""Regenerates the M5 / VDE replica-placement figure from raw_results.json
(CLAUDE.md rule 9 -- no manual figure edits).

EVERY LATENCY IN THIS FIGURE IS EMULATED. The axis label and the caption both
say so, because a reader who skims will otherwise take these milliseconds for
measurements of a real continuum. `experiments/e10_netem_live` has since shown
that these emulated latencies are REALISABLE on real nodes to within 0.5%, but
that calibrates the emulator; it does not move the machines into different
regions. See docs/METHODOLOGY.md sec 1.

THE SUBSTANTIVE CLAIM IS THE DISAGREEMENT, NOT THE CURVE. Adding replicas
reduces read latency, which is not interesting on its own. What is interesting
is that optimising the MEAN and optimising the WORST CASE select different
tiers in 4 of 9 scenario/budget cells: a read-weighted mean can look excellent
while one tier sits stranded at the far end of the worst link, and tail
latency is what a user actually experiences. So panel (b) is the point of the
figure and panel (a) is context for it.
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
    rows = data["rows"]
    scenarios = list(data["scenarios"])
    budgets = sorted({r["budget"] for r in rows})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analysis.plotting import (
        GRID_GRAY, ORACLE_GRAY, SERIES_AQUA, SERIES_BASELINE, SERIES_MITOSIS,
        STATUS_CRITICAL, STATUS_GOOD, apply_paper_style,
    )
    apply_paper_style()

    colors = dict(zip(scenarios, [SERIES_MITOSIS, SERIES_BASELINE, SERIES_AQUA]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5),
                                   gridspec_kw={"width_ratios": [1.15, 1]})

    # -- (a) what a replica budget buys --------------------------------------
    # The worst-case objective minimises the MAXIMUM read latency over tiers,
    # which does not involve the read weights at all -- so its curve is
    # identical in all three scenarios. Plotting it once per scenario would
    # draw three coincident lines, two of them invisible under the third, and
    # a reader would reasonably conclude the other scenarios had no data.
    # Drawn once, and the invariance is stated as the finding it is.
    worst = [next(r for r in rows if r["budget"] == b and r["objective"] == "worst")
             ["worst_read_ms"] for b in budgets]
    assert all(len({r["worst_read_ms"] for r in rows
                    if r["budget"] == b and r["objective"] == "worst"}) == 1
               for b in budgets), "worst-case latency varied by scenario; redraw per scenario"
    ax1.plot(budgets, worst, marker="o", color=ORACLE_GRAY, linewidth=2.6,
             label="worst case (identical in all 3 scenarios by construction)")
    for sc in scenarios:
        m = [next(r for r in rows if r["scenario"] == sc and r["budget"] == b
                  and r["objective"] == "mean")["mean_read_ms"] for b in budgets]
        ax1.plot(budgets, m, marker="s", color=colors[sc], linewidth=1.8,
                 linestyle="--", label=f"mean - {sc}")

    ax1.set_xticks(budgets)
    ax1.set_xlabel("replica budget (number of tiers holding a copy)")
    ax1.set_ylabel("read latency (ms, EMULATED)")
    ax1.set_title("(a) Worst case and mean improve at different rates")
    ax1.legend(fontsize=7.5, ncol=1, loc="upper right")

    # -- (b) where the two objectives choose differently ---------------------
    grid = np.zeros((len(scenarios), len(budgets)))
    labels = [["" for _ in budgets] for _ in scenarios]
    n_disagree = 0
    for i, sc in enumerate(scenarios):
        for j, b in enumerate(budgets):
            w = next(r for r in rows if r["scenario"] == sc and r["budget"] == b
                     and r["objective"] == "worst")
            m = next(r for r in rows if r["scenario"] == sc and r["budget"] == b
                     and r["objective"] == "mean")
            differs = w["chosen"] != m["chosen"]
            n_disagree += differs
            grid[i, j] = 1.0 if differs else 0.0
            labels[i][j] = (f"worst: {'+'.join(t[:4] for t in w['chosen'])}\n"
                            f"mean: {'+'.join(t[:4] for t in m['chosen'])}")

    from matplotlib.colors import ListedColormap
    ax2.imshow(grid, cmap=ListedColormap([SURFACE_OK := "#eef6ee", "#fdeaea"]),
               aspect="auto", vmin=0, vmax=1)
    for i in range(len(scenarios)):
        for j in range(len(budgets)):
            ax2.text(j, i, labels[i][j], ha="center", va="center", fontsize=7.5,
                     color=STATUS_CRITICAL if grid[i, j] else STATUS_GOOD)
    ax2.set_xticks(range(len(budgets)))
    ax2.set_xticklabels([f"budget {b}" for b in budgets])
    ax2.set_yticks(range(len(scenarios)))
    ax2.set_yticklabels(scenarios)
    ax2.set_xticks(np.arange(-0.5, len(budgets), 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, len(scenarios), 1), minor=True)
    ax2.grid(which="minor", color=GRID_GRAY, linewidth=1.0)
    ax2.grid(which="major", visible=False)
    ax2.tick_params(which="minor", length=0)
    ax2.set_title(f"(b) The objectives disagree in {n_disagree} of "
                  f"{len(scenarios) * len(budgets)} cells")

    fig.suptitle("Optimising mean read latency can strand a tier on the worst link "
                 "(latencies EMULATED)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig_replication.png", dpi=200)
    print(f"wrote {OUT / 'fig_replication.png'}")

    summary = {
        "latency_source": data["latency_source"],
        "n_cells": len(scenarios) * len(budgets),
        "n_disagreements": int(n_disagree),
        "disagreements": [
            {"scenario": sc, "budget": b,
             "worst_choice": next(r for r in rows if r["scenario"] == sc
                                  and r["budget"] == b and r["objective"] == "worst")["chosen"],
             "mean_choice": next(r for r in rows if r["scenario"] == sc
                                 and r["budget"] == b and r["objective"] == "mean")["chosen"]}
            for sc in scenarios for b in budgets
            if next(r for r in rows if r["scenario"] == sc and r["budget"] == b
                    and r["objective"] == "worst")["chosen"]
            != next(r for r in rows if r["scenario"] == sc and r["budget"] == b
                    and r["objective"] == "mean")["chosen"]],
        "note": ("Validates POLICY only. Absolute milliseconds are emulated and "
                 "must never be presented as measured -- see METHODOLOGY sec 1."),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {OUT / 'summary.json'}")
    print(f"  {n_disagree} of {len(scenarios) * len(budgets)} cells disagree")


if __name__ == "__main__":
    main()
