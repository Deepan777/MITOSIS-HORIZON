#!/usr/bin/env python3
"""Grouped (workflow-level) split conformal, alongside the expansion-level
construction that run.py already reports.

WHY THIS EXISTS. run.py forms one nonconformity score PER EXPANSION and takes
the conformal quantile over those scores (n_calib = 795 expansions). The
train/calibration/test split is taken at workflow level, which prevents
siblings from straddling a boundary, but it does NOT make the scored units
exchangeable: expansions inside one workflow share a task, a model class and a
parent chain, so the calibration sample is clustered. Split conformal's
finite-sample marginal guarantee assumes the calibration scores and the test
score are exchangeable draws; under clustering that assumption is not
satisfied at the expansion level, so the nominal guarantee is not established
for the expansion-level construction, however well the empirical coverage
happens to track the target.

WHAT THIS ADDS. A construction whose exchangeable unit is the WORKFLOW, which
is the level at which the corpus really is an i.i.d.-like sample: each
workflow is an independent agent run over an independently sampled task.

  score(workflow) = max over its expansions of (1 - P(observed fragment | ctx))

Taking the ceil((n+1)(1-delta))/n quantile over the n calibration WORKFLOW
scores yields, for a new exchangeable workflow,

  P( every expansion in that workflow is covered ) >= 1 - delta,

a simultaneous (all-expansions) guarantee. It is strictly stronger per
workflow than marginal per-expansion coverage, and it costs larger prediction
sets, which is the price of a guarantee that actually holds here.

Both constructions are reported so the manuscript can state precisely what is
guaranteed and what is merely observed. No experiment is run; this reads the
same committed STF stores as run.py.

  python3 experiments/e8_eo_calibration/grouped_conformal.py runs/**/m0_real.db
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from analysis.manifest import write_manifest  # noqa: E402
from mitosis.eo.conformal import ConformalExpansionOracle, context_key  # noqa: E402
from mitosis.eo.corpus import load_expansions, split_by_workflow  # noqa: E402

OUT = Path(__file__).resolve().parent


def nonconformity(eo: ConformalExpansionOracle, e) -> float:
    """1 - P(observed fragment | context), the same score run.py uses."""
    ctx = context_key(e.role, e.model_class, e.depth, depth_cap=eo.depth_cap)
    probs = dict(eo._ranked(ctx))
    return 1.0 - probs.get(e.fragment_key, 0.0)


def conformal_quantile(scores: list[float], delta: float) -> float:
    """The finite-sample corrected quantile, ceil((n+1)(1-delta))/n."""
    n = len(scores)
    q = min(1.0, math.ceil((n + 1) * (1.0 - delta)) / n)
    return float(np.quantile(scores, q, method="higher"))


def by_workflow(examples) -> dict[str, list]:
    g = defaultdict(list)
    for e in examples:
        g[e.run_id].append(e)
    return dict(g)


def evaluate_at_threshold(eo, examples, threshold: float) -> dict:
    """Coverage and set size at a fixed threshold, at both granularities."""
    groups = by_workflow(examples)
    n_exp = covered_exp = 0
    set_sizes: list[int] = []
    wf_total = wf_fully_covered = 0

    for _, exps in groups.items():
        wf_total += 1
        all_covered = True
        for e in exps:
            ctx = context_key(e.role, e.model_class, e.depth, depth_cap=eo.depth_cap)
            ranked = eo._ranked(ctx)
            kept = [(k, p) for k, p in ranked if (1.0 - p) <= threshold]
            if not kept and ranked:            # same non-empty rule as the oracle
                kept = [ranked[0]]
            keys = [k for k, _ in kept]
            set_sizes.append(len(keys))
            n_exp += 1
            if e.fragment_key in keys:
                covered_exp += 1
            else:
                all_covered = False
        wf_fully_covered += int(all_covered)

    return {
        "threshold": round(threshold, 4),
        "n_test_expansions": n_exp,
        "n_test_workflows": wf_total,
        "expansion_coverage": round(covered_exp / n_exp, 4) if n_exp else None,
        "expansion_miscoverage": round(1 - covered_exp / n_exp, 4) if n_exp else None,
        "workflow_full_coverage": round(wf_fully_covered / wf_total, 4) if wf_total else None,
        "workflow_miscoverage": round(1 - wf_fully_covered / wf_total, 4) if wf_total else None,
        "mean_set_size": round(float(np.mean(set_sizes)), 3) if set_sizes else None,
        "median_set_size": float(np.median(set_sizes)) if set_sizes else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("db_paths", nargs="+")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deltas", default="0.05,0.1,0.2,0.3")
    args = ap.parse_args()

    paths: list[Path] = []
    for p in args.db_paths:
        paths.extend(sorted(Path().glob(p)) if any(c in p for c in "*?[") else [Path(p)])

    examples = load_expansions(paths)
    train, cal, test = split_by_workflow(examples, seed=args.seed)
    cal_groups, test_groups = by_workflow(cal), by_workflow(test)

    print(f"corpus     : {len(examples)} expansions over "
          f"{len({e.run_id for e in examples})} workflows")
    print(f"calibration: {len(cal)} expansions over {len(cal_groups)} workflows")
    print(f"test       : {len(test)} expansions over {len(test_groups)} workflows")
    print()

    rows = []
    for d in [float(x) for x in args.deltas.split(",")]:
        eo = ConformalExpansionOracle(target_delta=d).fit(train)

        # (a) expansion-level: one score per expansion, n = 795.
        exp_scores = [nonconformity(eo, e) for e in cal]
        t_exp = conformal_quantile(exp_scores, d)

        # (b) grouped: one score per workflow (max over its expansions), n = 53.
        wf_scores = [max(nonconformity(eo, e) for e in exps)
                     for exps in cal_groups.values()]
        t_wf = conformal_quantile(wf_scores, d)

        r_exp = evaluate_at_threshold(eo, test, t_exp)
        r_wf = evaluate_at_threshold(eo, test, t_wf)
        rows.append({"target_delta": d,
                     "n_cal_expansions": len(exp_scores),
                     "n_cal_workflows": len(wf_scores),
                     "expansion_level": r_exp,
                     "grouped_workflow_level": r_wf})

        print(f"target delta = {d}")
        print(f"  expansion-level (n_cal={len(exp_scores)} expansions, threshold {t_exp:.4f})")
        print(f"     expansion miscoverage {r_exp['expansion_miscoverage']}"
              f"   workflow miscoverage {r_exp['workflow_miscoverage']}"
              f"   mean |C| {r_exp['mean_set_size']}")
        print(f"  grouped   (n_cal={len(wf_scores)} workflows, threshold {t_wf:.4f})")
        print(f"     expansion miscoverage {r_wf['expansion_miscoverage']}"
              f"   workflow miscoverage {r_wf['workflow_miscoverage']}"
              f"   mean |C| {r_wf['mean_set_size']}")
        print()

    payload = {
        "note": ("Re-analysis of the committed STF corpus. No experiment was run. "
                 "Compares the expansion-level split conformal construction that "
                 "run.py implements against a grouped construction whose "
                 "exchangeable unit is the workflow."),
        "expansion_level_construction": {
            "scored_unit": "one nonconformity score per expansion",
            "quantile_n": "number of calibration EXPANSIONS",
            "guarantee": ("marginal per-expansion coverage >= 1-delta IF calibration "
                          "and test expansions are exchangeable. Expansions are "
                          "clustered within workflows, so that assumption is not "
                          "satisfied exactly and the guarantee is not established; "
                          "reported coverage is an empirical measurement."),
        },
        "grouped_construction": {
            "scored_unit": "one score per workflow = max over its expansions",
            "quantile_n": "number of calibration WORKFLOWS",
            "guarantee": ("for a new exchangeable workflow, P(every expansion in it "
                          "is covered) >= 1-delta. Workflows are independent agent "
                          "runs over independently sampled tasks, so workflow-level "
                          "exchangeability is the defensible assumption."),
        },
        "results": rows,
    }
    (OUT / "grouped_conformal.json").write_text(json.dumps(payload, indent=1))
    print(f"wrote {OUT / 'grouped_conformal.json'}")
    write_manifest(OUT, experiment="e8_grouped_conformal",
                   filename="manifest_grouped_conformal.json",
                   params={"seed": args.seed, "deltas": args.deltas,
                           "aggregation": "max over expansions within a workflow"})


if __name__ == "__main__":
    main()
