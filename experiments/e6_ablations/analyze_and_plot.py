#!/usr/bin/env python3
"""Regenerates the M6/M7 baseline-comparison figure from raw_results.json
(CLAUDE.md rule 9 -- no manual figure edits).

The figure's claim, stated precisely so the caption can be checked against it:
HORIZON's advantage over a structure-oblivious scheduler GROWS with the
measured zeta/p_bar, and at the highest measured ratio it exceeds what the
clairvoyant optimal cache (Belady's MIN) can achieve. That second point is the
substantive one -- Belady is the best any EVICTION policy can do, so beating
it cannot be explained by better caching and has to come from anticipation
hiding zeta behind a parent's service time.

This is QUALITATIVE validation in the sense of CLAUDE.md rule 11: it tests the
predicted direction and ordering, not a fitted constant.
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
    regimes = data["regimes"]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analysis.plotting import (
        GRID_GRAY, ORACLE_GRAY, SERIES_AQUA, SERIES_BASELINE, SERIES_MITOSIS,
        apply_paper_style,
    )
    apply_paper_style()

    show = ["horizon", "belady_oracle", "lfu", "structure_oblivious_lru"]
    labels = {
        "horizon": "HORIZON (MITOSIS)",
        "belady_oracle": "Belady MIN (clairvoyant cache bound)",
        "lfu": "LFU cache",
        "structure_oblivious_lru": "structure-oblivious (ALG)",
    }
    colors = {
        "horizon": SERIES_MITOSIS,
        "belady_oracle": ORACLE_GRAY,
        "lfu": SERIES_BASELINE,
        "structure_oblivious_lru": SERIES_AQUA,
    }

    ratios, speedups = [], {s: [] for s in show}
    for r in regimes:
        name, ratio = r["name"], r["ratio"]
        base = np.median([x["makespan"] for x in rows
                          if x["regime"] == name and x["scheduler"] == "structure_oblivious_lru"])
        ratios.append(ratio)
        for s in show:
            med = np.median([x["makespan"] for x in rows
                             if x["regime"] == name and x["scheduler"] == s])
            speedups[s].append(base / med)

    order = np.argsort(ratios)
    xs = np.array(ratios)[order]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for s in show:
        ys = np.array(speedups[s])[order]
        style = dict(marker="o", linewidth=2.0)
        if s == "belady_oracle":
            # Oracle bounds are drawn as neutral dashed references, never as a
            # competing categorical series (analysis/plotting.py convention).
            style = dict(marker="s", linewidth=1.6, linestyle="--")
        ax.plot(xs, ys, color=colors[s], label=labels[s], **style)

    ax.axhline(1.0, color=GRID_GRAY, linewidth=1.0)
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{v:g}" for v in xs])
    ax.set_xlabel(r"measured $\zeta / \bar{p}$  (from M0, real hardware)")
    ax.set_ylabel("speedup vs structure-oblivious")
    ax.set_title("Anticipation beats optimal caching only where setup cost dominates")
    ax.legend(fontsize=8, loc="upper left")

    for x, y in zip(xs, np.array(speedups["horizon"])[order]):
        ax.annotate(f"{y:.2f}x", (x, y), textcoords="offset points", xytext=(0, 8),
                    fontsize=8, ha="center", color=SERIES_MITOSIS)

    fig.tight_layout()
    fig.savefig(OUT / "fig_baselines.png", dpi=200)
    print(f"wrote {OUT / 'fig_baselines.png'}")

    summary = {"regimes": regimes, "speedup_vs_oblivious": {
        s: {regimes[i]["name"]: round(float(speedups[s][i]), 4) for i in range(len(regimes))}
        for s in show}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
