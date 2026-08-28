#!/usr/bin/env python3
"""Regenerates the canonicalisation-barrier figure from raw_results.json
(CLAUDE.md rule 9 -- no manual figure edits).

WHAT THE FIGURE HAS TO SHOW. The semantic key has two failure directions and
they are NOT symmetric:

  left of sigma  -- pairs that ARE equivalent. Failing to collide costs
                    redundant work. A performance problem.
  right of sigma -- pairs that are NOT equivalent. Colliding substitutes one
                    result for another. A CORRECTNESS problem.

A single "accuracy" curve would average those together and hide the
asymmetry, so the panel is split at sigma and the two regions are labelled by
what a failure there actually costs. The operating point the paper defends
(128 bits) is the one that keeps the right-hand region near zero, not the one
that maximises dedup.

The exact-match baseline is drawn because it is the honest comparison and it
is flat at zero everywhere: it is structurally incapable of recognising
sigma-equivalent work, which is why THREATS #4 said this coupling could not
be demonstrated before scl/lsh_key.py existed.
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
    rows, sigma = data["rows"], data["sigma_rad"]
    widths = data["bit_widths"]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analysis.plotting import (
        GRID_GRAY, ORACLE_GRAY, SERIES_AQUA, SERIES_BASELINE, SERIES_MITOSIS,
        STATUS_CRITICAL, apply_paper_style,
    )
    apply_paper_style()

    # Fixed hue order (analysis/plotting.py convention): the defended operating
    # point gets the method colour, the rest are references.
    colors = {128: SERIES_MITOSIS, 64: SERIES_BASELINE, 32: SERIES_AQUA, 16: ORACLE_GRAY}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4),
                                   gridspec_kw={"width_ratios": [1.35, 1]})

    # -- panel (a): the whole collision curve, split at sigma ----------------
    for nb in widths:
        sel = sorted([r for r in rows if r["n_bits"] == nb], key=lambda r: r["angle_rad"])
        xs = [r["angle_rad"] for r in sel]
        ys = [r["simhash_collision_rate"] for r in sel]
        ax1.plot(xs, ys, marker="o", markersize=4, color=colors[nb],
                 label=f"SimHash, {nb} bits",
                 linewidth=2.4 if nb == 128 else 1.5)

    exact = sorted([r for r in rows if r["n_bits"] == widths[0]],
                   key=lambda r: r["angle_rad"])
    ax1.plot([r["angle_rad"] for r in exact],
             [r["exact_match_collision_rate"] for r in exact],
             linestyle=":", color=STATUS_CRITICAL, linewidth=2.0,
             label="exact-match key (flat at 0)")

    ax1.axvline(sigma, color=GRID_GRAY, linestyle="--", linewidth=1.4)
    ax1.set_xscale("symlog", linthresh=0.01)
    # symlog is used so angle 0 (bit-identical inputs) is representable, but it
    # renders a negative decade by default; angles are non-negative, so clamp.
    ax1.set_xlim(0, max(r["angle_rad"] for r in rows) * 1.2)
    ax1.set_xlabel("angular separation between the two executions (rad)")
    ax1.set_ylabel("collision rate")
    ax1.set_ylim(-0.03, 1.03)

    top = ax1.get_ylim()[1]
    ax1.annotate(rf"$\sigma$={sigma}", (sigma, top * 0.98), fontsize=9,
                 ha="center", va="top",
                 textcoords="offset points", xytext=(0, -2))
    ax1.annotate("equivalent pairs\ncolliding here is DESIRED\n(missing = wasted work)",
                 (0.004, 0.30), fontsize=8, color=ORACLE_GRAY, ha="center")
    ax1.annotate("non-equivalent pairs\ncolliding here is a\nCORRECTNESS violation",
                 (0.45, 0.62), fontsize=8, color=STATUS_CRITICAL, ha="center")
    ax1.set_title("(a) The two failure directions are not symmetric")
    ax1.legend(fontsize=8, loc="center left")

    # -- panel (b): the trade-off the operating point is chosen from ---------
    dedup, over = [], []
    for nb in widths:
        ins = [r for r in rows if r["n_bits"] == nb and r["within_sigma"]]
        outs = [r for r in rows if r["n_bits"] == nb and not r["within_sigma"]]
        dedup.append(float(np.mean([r["simhash_collision_rate"] for r in ins])))
        over.append(float(np.mean([r["simhash_collision_rate"] for r in outs])))

    x = np.arange(len(widths))
    ax2.bar(x - 0.2, dedup, width=0.38, color=SERIES_MITOSIS,
            label=r"dedup within $\sigma$  (want high)")
    ax2.bar(x + 0.2, over, width=0.38, color=STATUS_CRITICAL,
            label=r"over-collision beyond $\sigma$  (want ~0)")
    for i, (d, o) in enumerate(zip(dedup, over)):
        ax2.annotate(f"{d:.2f}", (i - 0.2, d), textcoords="offset points",
                     xytext=(0, 3), ha="center", fontsize=8)
        ax2.annotate(f"{o:.3f}", (i + 0.2, o), textcoords="offset points",
                     xytext=(0, 3), ha="center", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{w}\nbits" for w in widths])
    ax2.set_ylabel("mean collision rate")
    ax2.set_title("(b) Why 128 bits is the defensible point")
    ax2.legend(fontsize=8)

    fig.suptitle("Wider keys trade recoverable dedup for a near-zero correctness risk",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig_drift_barriers.png", dpi=200)
    print(f"wrote {OUT / 'fig_drift_barriers.png'}")

    summary = {
        "sigma_rad": sigma, "bit_widths": widths,
        "dedup_within_sigma": dict(zip(map(str, widths), map(lambda v: round(v, 4), dedup))),
        "over_collision_beyond_sigma": dict(zip(map(str, widths),
                                                map(lambda v: round(v, 4), over))),
        "exact_match_dedup_within_sigma": round(float(np.mean(
            [r["exact_match_collision_rate"] for r in rows if r["within_sigma"]])), 6),
        "note": ("P(collision) = (1 - theta/pi)^n_bits is smooth in angle; there is "
                 "no hard cutoff at sigma. Phrase the claim probabilistically."),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {OUT / 'summary.json'}")
    for w, d, o in zip(widths, dedup, over):
        print(f"  {w:4d} bits: dedup {d:.3f}  over-collision {o:.4f}")


if __name__ == "__main__":
    main()
