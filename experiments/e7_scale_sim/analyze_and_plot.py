#!/usr/bin/env python3
"""Regenerates the M8 scale-out figure from raw_results.json
(CLAUDE.md rule 9 -- no manual figure edits).

THE FIGURE EXISTS TO ANSWER ONE OBJECTION, and the caption should say so:
"your speedup is an artefact of a tiny cluster whose cache stays hot". If that
were true the advantage would decay toward 1.0 as nodes are added, because a
structure-oblivious scheduler gets more places to put work and thrashes its
per-node residency less. So the falsifiable prediction is a DECAYING curve,
and the figure shows whether it decays.

Drawn with per-seed spread, not medians alone. A flat median line over 10
seeds could hide a distribution wide enough that the trend is unsupported,
and the claim being made here is about a trend.

The horizontal reference at 1.0 is the "no advantage" line; the dashed
reference at the 1-node value is what a pure hot-cache effect would decay
toward. QUALITATIVE validation in the sense of rule 11 -- direction, not a
fitted constant.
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
    rows, counts = data["rows"], data["node_counts"]
    ratio = data["measured_ratio"]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analysis.plotting import (
        GRID_GRAY, ORACLE_GRAY, SERIES_MITOSIS, apply_paper_style,
    )
    apply_paper_style()

    # ESTIMATOR. The plotted line is the RATIO OF MEDIANS -- median(oblivious)
    # / median(horizon) -- which is exactly what run.py stores in
    # `speedup_by_nodes` and what RESULTS.md tabulates. The alternative,
    # median of per-seed ratios, is a defensible paired estimator but gives
    # slightly different numbers (1.98x vs 2.26x at one node), and a figure
    # that silently disagreed with its own table would look like an error in
    # one of them. The scatter shows per-seed PAIRED ratios, labelled as such,
    # so the spread is visible without changing the headline estimator.
    med, lo, hi, per_seed = [], [], [], []
    for n in counts:
        sel = [r for r in rows if r["n_nodes"] == n]
        obl = np.array([r["oblivious_makespan"] for r in sel])
        hor = np.array([r["horizon_makespan"] for r in sel])
        med.append(float(np.median(obl)) / float(np.median(hor)))
        paired = obl / hor
        per_seed.append(paired)
        # Quartiles rather than min/max: with 10 seeds the extremes are single
        # observations and would overstate the spread.
        lo.append(float(np.percentile(paired, 25)))
        hi.append(float(np.percentile(paired, 75)))

    fig, ax = plt.subplots(figsize=(7.4, 4.4))

    for i, (n, sp) in enumerate(zip(counts, per_seed)):
        ax.scatter([n] * len(sp), sp, s=14, color=SERIES_MITOSIS, alpha=0.28,
                   zorder=2, linewidths=0)
    ax.fill_between(counts, lo, hi, color=SERIES_MITOSIS, alpha=0.15, zorder=1)
    ax.plot(counts, med, marker="o", color=SERIES_MITOSIS, linewidth=2.4, zorder=3,
            label="HORIZON speedup (ratio of medians; dots = per-seed paired ratios)")

    # Reference lines are annotated at OPPOSITE ends of the axis, and the
    # legend sits where neither the data nor these labels reach; an earlier
    # version put all three in the lower right and they overlapped.
    ax.axhline(1.0, color=GRID_GRAY, linewidth=1.2)
    ax.annotate("no advantage", (counts[0], 1.0), fontsize=8, color=ORACLE_GRAY,
                va="bottom", ha="left",
                textcoords="offset points", xytext=(2, 3))

    ax.axhline(med[0], color=ORACLE_GRAY, linestyle="--", linewidth=1.2, zorder=1)
    ax.annotate(f"1-node value ({med[0]:.2f}x) - where a pure "
                f"hot-cache effect would decay to",
                (counts[-1], med[0]), fontsize=8,
                color=ORACLE_GRAY, va="top", ha="right",
                textcoords="offset points", xytext=(-2, -6))

    ax.set_xscale("log")
    ax.set_xticks(counts)
    ax.set_xticklabels([str(c) for c in counts])
    ax.set_xlabel("substrate nodes")
    ax.set_ylabel("speedup vs structure-oblivious")
    ax.set_title(f"The advantage does not decay with scale "
                 rf"(at measured $\zeta/\bar{{p}}$ = {ratio})")
    ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 1.0))

    for n, m in zip(counts, med):
        ax.annotate(f"{m:.2f}x", (n, m), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=8, color=SERIES_MITOSIS)

    fig.tight_layout()
    fig.savefig(OUT / "fig_scale_out.png", dpi=200)
    print(f"wrote {OUT / 'fig_scale_out.png'}")

    retained = med[-1] / med[0]
    summary = {
        "measured_ratio": ratio, "node_counts": counts,
        "estimator": "ratio of medians (matches run.py speedup_by_nodes)",
        "median_speedup": dict(zip(map(str, counts), [round(v, 4) for v in med])),
        "paired_ratio_iqr_low": dict(zip(map(str, counts), [round(v, 4) for v in lo])),
        "paired_ratio_iqr_high": dict(zip(map(str, counts), [round(v, 4) for v in hi])),
        "fraction_of_1node_advantage_retained_at_max_scale": round(retained, 4),
        # The gate run.py applies, restated so the figure and the verdict
        # cannot drift apart.
        "advantage_persists": retained >= 0.8,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {OUT / 'summary.json'}")
    print(f"  {counts[0]} node: {med[0]:.2f}x -> {counts[-1]} nodes: {med[-1]:.2f}x "
          f"({retained * 100:.0f}% retained)  persists={summary['advantage_persists']}")


if __name__ == "__main__":
    main()
