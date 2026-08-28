#!/usr/bin/env python3
"""Regenerates the M2 Expansion-Oracle calibration figure from summary.json
(CLAUDE.md rule 9 -- no manual figure edits).

Reads summary.json because that IS this experiment's data artefact: run.py
emits one row per operating point rather than per-prediction records. Noted
explicitly so the absence of a raw_results.json here is not mistaken for a
missing file.

WHAT THE FIGURE MUST ESTABLISH, in the order a sceptical reader needs it:

  (a) VALIDITY. Split conformal prediction promises finite-sample coverage:
      empirical miscoverage at or below the target. The diagonal is that
      promise, and a point on or under it is a kept promise. This panel is
      the one that licenses using delta as a parameter anywhere else in the
      paper -- e6's delta sweep is anchored at the 0.088 measured here.

  (b) THE PRICE. Validity is trivial to achieve by predicting everything, so
      panel (a) alone proves nothing useful. Set size is what validity costs:
      demand less miscoverage and the oracle hedges over more candidates,
      which is exactly what erodes HORIZON's benefit because a reservation
      must commit to ONE model class.

Together they say: the oracle is honest, and here is what honesty costs.
Reporting (a) without (b) would be the standard way to make a conformal
predictor look better than it is.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

OUT = Path(__file__).resolve().parent


def main() -> None:
    data = json.loads((OUT / "summary.json").read_text())
    res = sorted(data["results"], key=lambda r: r["target_delta"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analysis.plotting import (
        GRID_GRAY, ORACLE_GRAY, SERIES_BASELINE, SERIES_MITOSIS, STATUS_GOOD,
        apply_paper_style,
    )
    apply_paper_style()

    tgt = [r["target_delta"] for r in res]
    emp = [r["empirical_delta"] for r in res]
    eps = [r["empirical_epsilon"] for r in res]
    size = [r["mean_set_size"] for r in res]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.3))

    # -- (a) validity --------------------------------------------------------
    lim = max(tgt) * 1.12
    ax1.plot([0, lim], [0, lim], linestyle="--", color=ORACLE_GRAY, linewidth=1.3,
             label="target level (empirical = target)")
    ax1.fill_between([0, lim], [0, 0], [0, lim], color=STATUS_GOOD, alpha=0.07)
    ax1.plot(tgt, emp, marker="o", color=SERIES_MITOSIS, linewidth=2.2,
             label="measured empirical miscoverage")
    for t, e in zip(tgt, emp):
        ax1.annotate(f"{e:.3f}", (t, e), textcoords="offset points", xytext=(6, -10),
                     fontsize=8, color=SERIES_MITOSIS)
    ax1.annotate("at or below\ntarget", (lim * 0.62, lim * 0.22),
                 fontsize=8, color=ORACLE_GRAY, ha="center")
    ax1.set_xlim(0, lim)
    ax1.set_ylim(0, lim)
    ax1.set_xlabel(r"target miscoverage  $\delta$")
    ax1.set_ylabel(r"empirical miscoverage")
    ax1.set_title("(a) Observed miscoverage at or below target")
    ax1.legend(fontsize=8, loc="upper left")

    # -- (b) the price -------------------------------------------------------
    ax2.plot(tgt, size, marker="o", color=SERIES_MITOSIS, linewidth=2.2,
             label=r"mean $|C_\delta(v)|$  (candidates the oracle hedges over)")
    ax2.set_xlabel(r"target miscoverage  $\delta$")
    ax2.set_ylabel(r"mean prediction-set size")
    ax2.axhline(1.0, color=GRID_GRAY, linewidth=1.2)
    ax2.annotate("1.0 = a single committed prediction", (max(tgt), 1.0), fontsize=8,
                 color=ORACLE_GRAY, ha="right", va="bottom",
                 textcoords="offset points", xytext=(0, 3))

    ax2b = ax2.twinx()
    ax2b.plot(tgt, eps, marker="s", linestyle="--", color=SERIES_BASELINE,
              linewidth=1.6, label=r"calibration error  $\epsilon$")
    ax2b.set_ylabel(r"calibration error  $\epsilon$", color=SERIES_BASELINE)
    ax2b.tick_params(axis="y", colors=SERIES_BASELINE)
    ax2b.grid(False)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    ax2.set_title("(b) What the targeted level costs")

    fig.suptitle(f"Expansion Oracle calibration on {data['n_expansions']:,} real "
                 f"expansions from {data['n_workflows']} workflows "
                 f"(held-out split: {res[0]['n_test']} expansions)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig_eo_calibration.png", dpi=200)
    print(f"wrote {OUT / 'fig_eo_calibration.png'}")

    out = {
        "n_expansions": data["n_expansions"], "n_workflows": data["n_workflows"],
        "n_train": data["n_train"], "n_calib": data["n_calib"], "n_test": data["n_test"],
        "points": [{"target_delta": r["target_delta"],
                    "empirical_delta": r["empirical_delta"],
                    "empirical_epsilon": r["empirical_epsilon"],
                    "mean_set_size": r["mean_set_size"],
                    "valid": r["empirical_delta"] <= r["target_delta"]} for r in res],
        "all_operating_points_valid": all(r["empirical_delta"] <= r["target_delta"]
                                          for r in res),
        "note": ("Split at the WORKFLOW level, so siblings never straddle "
                 "train/calibration/test. Data source is summary.json, which is "
                 "this experiment's raw artefact."),
    }
    (OUT / "figure_summary.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT / 'figure_summary.json'}")
    for r in res:
        ok = "valid" if r["empirical_delta"] <= r["target_delta"] else "VIOLATED"
        print(f"  target d={r['target_delta']:.2f}  empirical={r['empirical_delta']:.3f}"
              f"  eps={r['empirical_epsilon']:.3f}  |C|={r['mean_set_size']:.2f}  {ok}")


if __name__ == "__main__":
    main()
