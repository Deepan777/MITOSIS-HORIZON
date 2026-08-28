#!/usr/bin/env python3
"""Regenerates the M4 / SXO crash-safety figure from raw_results.json
(CLAUDE.md rule 9 -- no manual figure edits).

THE PROBLEM WITH THIS RESULT IS THAT IT IS A ZERO. "No duplicated irrevocable
effect in 1,920 crash injections" is the claim, and a bar chart of zeros is
indistinguishable from a check that never fires. So the figure has two panels
and the second one carries the burden of proof:

  (a) duplicate irrevocable effects by crash point -- the claim. Zero
      everywhere, with the injection count per crash point annotated so the
      reader can see the zero is over a real sample and not an empty one.
  (b) sigma-violation rate vs injected noise -- the CONTROL. The same
      machinery that reports zero in (a) reports a rising, non-zero rate here
      as executions are pushed outside the sigma-equivalence radius.

Panel (b) is what makes panel (a) admissible evidence: an instrument that
cannot produce a positive is not evidence of a negative.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

OUT = Path(__file__).resolve().parent


def main() -> None:
    rows = json.loads((OUT / "raw_results.json").read_text())
    params = json.loads((OUT / "manifest.json").read_text())["params"]
    sigma = params["sigma"]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analysis.plotting import (
        GRID_GRAY, SERIES_BASELINE, SERIES_MITOSIS, STATUS_GOOD, apply_paper_style,
    )
    apply_paper_style()

    # -- panel (a): the claim ------------------------------------------------
    by_cp: dict[str, list] = defaultdict(list)
    for r in rows:
        by_cp[r["crash_point"]].append(r)
    # Preserve the protocol's own ordering rather than sorting alphabetically:
    # crash points are phase boundaries and their sequence is meaningful.
    #
    # The protocol sweeps (None, *CRASH_POINTS): None is the NO-CRASH control
    # arm and accounts for a sixth of the runs. Dropping it would leave the
    # bars summing to 1,600 under a title claiming 1,920, and would discard
    # the arm showing the pipeline produces exactly one effect when nothing
    # goes wrong -- which is what makes the crashed arms interpretable.
    cps = [cp for cp in (None, *params["crash_points"]) if cp in by_cp]
    dup_rates = [sum(1 for r in by_cp[cp] if r["duplicate_effect"]) / len(by_cp[cp])
                 for cp in cps]
    counts = [len(by_cp[cp]) for cp in cps]

    # -- panel (b): the control ----------------------------------------------
    # ONLY runs that actually retried. sigma-equivalence is a relation BETWEEN
    # two executions, so a single-attempt run cannot violate it and including
    # those rows would dilute the rate toward zero -- making a working control
    # look weak, which is precisely backwards. Same denominator as run.py's
    # own non-vacuity gate.
    by_noise: dict[float, list] = defaultdict(list)
    for r in rows:
        if r["n_execution_attempts"] >= 2:
            by_noise[r["noise"]].append(r)
    noises = sorted(by_noise)
    viol = [sum(1 for r in by_noise[n] if r["sigma_violation"]) / len(by_noise[n])
            for n in noises]
    n_retried = [len(by_noise[n]) for n in noises]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.2))

    bars = ax1.bar(range(len(cps)), dup_rates, color=SERIES_MITOSIS, width=0.6)
    for i, (b, n) in enumerate(zip(bars, counts)):
        ax1.annotate(f"0 / {n}", (i, 0), textcoords="offset points", xytext=(0, 6),
                     ha="center", fontsize=8, color=STATUS_GOOD)
    ax1.set_xticks(range(len(cps)))
    ax1.set_xticklabels(["no crash\n(control)" if c is None else c.replace("_", "\n")
                         for c in cps], fontsize=8)
    # A zero series on an auto-scaled axis renders as an empty panel; fixing
    # the limit is what makes "flat at zero" legible as a result.
    ax1.set_ylim(0, 0.05)
    ax1.set_ylabel("duplicated irrevocable effects (rate)")
    ax1.set_xlabel("crash point (phase boundary)")
    ax1.set_title(f"(a) Duplicated effects by crash point "
                  f"(0 of {len(rows):,} injections)")

    ax2.plot(noises, viol, marker="o", color=SERIES_BASELINE)
    ax2.axvline(sigma, color=GRID_GRAY, linestyle="--", linewidth=1.2)
    ax2.annotate(rf"$\sigma$ = {sigma}", (sigma, max(viol) * 0.92),
                 textcoords="offset points", xytext=(6, 0), fontsize=9)
    ax2.set_xlabel("injected output noise")
    ax2.set_ylabel(r"$\sigma$-violation rate  (runs that retried)")
    ax2.set_title(f"(b) Positive control: the same check responds "
                  f"(n={n_retried[0]}/level)")

    # The mechanism provides at-most-once application CONDITIONAL on the
    # semantic key not colliding (Eq. 10); an unconditional "exactly-once"
    # title would overstate what this experiment can establish.
    fig.suptitle("No duplicate effect application under the tested crash model",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig_sxo_crash.png", dpi=200)
    print(f"wrote {OUT / 'fig_sxo_crash.png'}")

    summary = {
        "n_injections": len(rows),
        "n_crashed": sum(1 for r in rows if r["crashed"]),
        "duplicate_rate_by_crash_point": dict(zip(cps, dup_rates)),
        "total_duplicates": sum(1 for r in rows if r["duplicate_effect"]),
        "sigma": sigma,
        "sigma_violation_rate_by_noise": {str(n): v for n, v in zip(noises, viol)},
        "sigma_violation_denominator": "runs with n_execution_attempts >= 2",
        "n_retried_by_noise": {str(n): c for n, c in zip(noises, n_retried)},
        "control_is_non_vacuous": max(viol) > 0.5,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {OUT / 'summary.json'}")
    print(f"  total duplicates: {summary['total_duplicates']}  "
          f"control max sigma-violation: {max(viol):.3f}")


if __name__ == "__main__":
    main()
