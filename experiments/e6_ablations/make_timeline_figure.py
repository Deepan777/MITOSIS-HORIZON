#!/usr/bin/env python3
"""Conceptual timeline: where the anticipation window comes from.

This is the figure that has to carry the paper's idea without the reader
having to parse a results plot first. It contrasts the two decision timings
on a common clock:

  reactive  -- the load cannot begin until the child exists, so setup sits on
               the child's critical path in full
  HORIZON   -- the load begins when the PARENT starts, so the part of setup
               that fits inside the parent's remaining service time is removed
               from the child's critical path

It also shows the two outcomes that make the mechanism safe rather than merely
optimistic: a prediction miss falls back to the ordinary path, and the cap
gamma bounds how much capacity speculation may hold.

Drawn to scale from the ratio the paper actually measures, so the proportions
a reader eyeballs correspond to a real regime rather than to an illustration.
No experimental data is read; this is a schematic and is labelled as one.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

OUT = Path(__file__).resolve().parent

# Proportions follow the measured high-ratio regime: setup dominates service.
P_PARENT = 3.0      # parent service time
ZETA = 6.0          # model setup cost
P_CHILD = 3.0       # child service time


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from analysis.plotting import (
        GRID_GRAY, ORACLE_GRAY, SERIES_BASELINE, SERIES_MITOSIS, STATUS_CRITICAL,
        apply_paper_style,
    )
    apply_paper_style()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.4, 4.3), sharex=True)
    H = 0.42

    # ---- (a) reactive -----------------------------------------------------
    ax1.broken_barh([(0, P_PARENT)], (1 - H / 2, H), color=SERIES_BASELINE)
    ax1.text(P_PARENT / 2, 1, "parent executes", ha="center", va="center",
             color="white", fontsize=8.5)

    ax1.broken_barh([(P_PARENT, ZETA)], (0 - H / 2, H), color=ORACLE_GRAY)
    ax1.text(P_PARENT + ZETA / 2, 0, r"model setup  $\zeta$", ha="center",
             va="center", color="white", fontsize=8.5)
    ax1.broken_barh([(P_PARENT + ZETA, P_CHILD)], (0 - H / 2, H),
                    color=SERIES_MITOSIS)
    ax1.text(P_PARENT + ZETA + P_CHILD / 2, 0, "child executes", ha="center",
             va="center", color="white", fontsize=8.5)

    ax1.axvline(P_PARENT, color=STATUS_CRITICAL, linestyle="--", linewidth=1.3)
    ax1.annotate("child becomes schedulable\n(load cannot start earlier)",
                 (P_PARENT, 1.62), fontsize=7.8, color=STATUS_CRITICAL,
                 ha="center", va="top")
    ax1.set_title("(a) Reactive: setup is fully exposed on the child's critical path",
                  fontsize=10, loc="left")

    # ---- (b) HORIZON ------------------------------------------------------
    ax2.broken_barh([(0, P_PARENT)], (1 - H / 2, H), color=SERIES_BASELINE)
    ax2.text(P_PARENT / 2, 1, "parent executes", ha="center", va="center",
             color="white", fontsize=8.5)

    # Setup begins at parent start; the overlapped portion is hatched.
    ax2.broken_barh([(0, P_PARENT)], (0 - H / 2, H), color=ORACLE_GRAY,
                    hatch="///", edgecolor="white", linewidth=0.0)
    ax2.broken_barh([(P_PARENT, ZETA - P_PARENT)], (0 - H / 2, H), color=ORACLE_GRAY)
    ax2.text(P_PARENT / 2, 0, "overlapped", ha="center", va="center",
             color="white", fontsize=8)
    ax2.text(P_PARENT + (ZETA - P_PARENT) / 2, 0, "exposed", ha="center",
             va="center", color="white", fontsize=8)
    ax2.broken_barh([(ZETA, P_CHILD)], (0 - H / 2, H), color=SERIES_MITOSIS)
    ax2.text(ZETA + P_CHILD / 2, 0, "child executes", ha="center", va="center",
             color="white", fontsize=8.5)

    ax2.axvline(0, color=SERIES_MITOSIS, linestyle="--", linewidth=1.3)
    ax2.annotate("reservation opens at PARENT START\n"
                 r"(bounded by cap $\gamma$; a miss falls back to (a))",
                 (0.08, 1.62), fontsize=7.8, color=SERIES_MITOSIS,
                 ha="left", va="top")

    # The saving, marked on the child's row.
    ax2.annotate("", xy=(P_PARENT + ZETA + P_CHILD, -0.62), xytext=(ZETA + P_CHILD, -0.62),
                 arrowprops=dict(arrowstyle="<->", color=STATUS_CRITICAL, lw=1.3))
    ax2.text((ZETA + P_CHILD + P_PARENT + ZETA + P_CHILD) / 2, -0.78,
             "makespan saved", ha="center", va="top", fontsize=8,
             color=STATUS_CRITICAL)

    ax2.set_title("(b) HORIZON: the parent's service time is an anticipation window",
                  fontsize=10, loc="left")
    ax2.set_xlabel("time")

    for ax in (ax1, ax2):
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["substrate\nnode", "parent"], fontsize=8)
        ax.set_ylim(-1.05, 1.75)
        ax.set_xlim(-0.4, P_PARENT + ZETA + P_CHILD + 0.4)
        ax.grid(axis="x", color=GRID_GRAY, linewidth=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)

    # Figure-level legend below both panels: an in-axes legend collided with
    # the annotation marking when the child becomes schedulable.
    fig.legend(handles=[
        Patch(facecolor=SERIES_BASELINE, label="parent service"),
        Patch(facecolor=ORACLE_GRAY, label=r"model setup $\zeta$"),
        Patch(facecolor=SERIES_MITOSIS, label="child service"),
    ], fontsize=8, ncol=3, loc="lower center", framealpha=0,
        bbox_to_anchor=(0.5, -0.02))

    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "fig_anticipation_window.png", dpi=220)
    print(f"wrote {OUT / 'fig_anticipation_window.png'}")


if __name__ == "__main__":
    main()
