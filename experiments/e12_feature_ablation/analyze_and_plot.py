#!/usr/bin/env python3
"""Renders the E12 feature-ablation figure from raw_results.json (rule 9).

The figure plots prediction-set size, not coverage. Every feature subset meets
its coverage target -- that is what conformal calibration guarantees, and it is
why coverage cannot rank the subsets. What separates them is how large a set
they need in order to get there, because |C_delta(v)| is the quantity the
reservation budget is spent on: a predictor that covers by naming eighteen
candidate fragments has told the broker nothing it can act on.

  python3 experiments/e12_feature_ablation/analyze_and_plot.py
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analysis.plotting import (  # noqa: E402
    ORACLE_GRAY, SERIES_BASELINE, SERIES_MITOSIS, apply_paper_style,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="experiments/e12_feature_ablation")
    args = ap.parse_args()
    d = Path(args.dir)

    rows = json.loads((d / "raw_results.json").read_text())
    summary = json.loads((d / "summary.json").read_text())
    target_delta = summary["delta"]

    order = [[], ["depth"], ["model_class"], ["role"],
             ["model_class", "depth"], ["role", "depth"],
             ["role", "model_class"], ["role", "model_class", "depth"]]

    labels, sizes, eps, errs = [], [], [], []
    for feats in order:
        sel = [r for r in rows if r["features"] == feats]
        if not sel:
            continue
        s = [r["mean_set_size"] for r in sel]
        e = [r["empirical_epsilon"] for r in sel if r["empirical_epsilon"] is not None]
        labels.append("+".join(feats) if feats else "none")
        sizes.append(statistics.median(s))
        errs.append((statistics.median(s) - min(s), max(s) - statistics.median(s)))
        eps.append(statistics.median(e) if e else float("nan"))

    apply_paper_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))

    colours = [SERIES_MITOSIS if lab == "role+model_class+depth" else ORACLE_GRAY
               for lab in labels]
    ax1.bar(range(len(sizes)), sizes, color=colours,
            yerr=list(zip(*errs)), capsize=3, ecolor=ORACLE_GRAY)
    ax1.set_xticks(range(len(labels)))
    ax1.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    ax1.set_ylabel(r"mean $|C_\delta(v)|$ at target coverage")
    ax1.set_title("Prediction-set size (lower is better)")

    ax2.bar(range(len(eps)), eps, color=colours)
    ax2.set_xticks(range(len(labels)))
    ax2.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    ax2.set_ylabel(r"empirical $\epsilon$")
    ax2.set_title("Class error among covered predictions")

    fig.suptitle(
        f"Expansion-oracle feature ablation, "
        f"median of {len(summary['seeds'])} workflow-level splits at "
        rf"$\delta={target_delta}$. Every subset meets coverage; set size separates them.",
        fontsize=9)
    fig.tight_layout()
    out = d / "fig_feature_ablation.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
