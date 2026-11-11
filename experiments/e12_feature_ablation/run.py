#!/usr/bin/env python3
"""E12: leave-one-out and build-up ablation over the Expansion Oracle's
conditioning features.

Why this exists. The deployed oracle conditions on (role, model_class, depth).
That choice was stated but never justified: nothing in the paper showed what
each feature contributes, so a reader could not tell whether the key was
designed or merely assumed. Reviewers of the first submission raised exactly
this. This experiment measures it.

What it varies and what it holds fixed. Only the context key changes. The same
corpus, the same workflow-level split, the same conformal calibration and the
same evaluation run for every subset, and all of them drive the SAME
ConformalExpansionOracle the paper evaluates -- restricting its `features`
field rather than reimplementing a restricted predictor. A separate
implementation could differ from the deployed one in ways this ablation would
then misattribute to the features.

Reading the result. Coverage alone cannot rank these: a predictor can always
hit its coverage target by emitting larger sets, and a set large enough to
contain everything is useless to a scheduler that must choose what to warm.
The quantity that matters is set size AT the target coverage, because
|C_delta(v)| is what the reservation budget is spent on. n_contexts_learned is
reported alongside it because it exposes the mechanism: a richer key
conditions more sharply but splits a fixed corpus across more contexts, and
past some point the second effect dominates.

  python3 experiments/e12_feature_ablation/run.py 'data/traces/**/m0_real.db'
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.manifest import git_dirty as _shared_git_dirty  # noqa: E402
from analysis.manifest import git_sha as _shared_git_sha  # noqa: E402
from analysis.manifest import write_manifest  # noqa: E402

from mitosis.eo.conformal import ConformalExpansionOracle  # noqa: E402
from mitosis.eo.corpus import load_expansions, split_by_workflow  # noqa: E402

ALL_FEATURES = ("role", "model_class", "depth")


def feature_subsets() -> list[tuple[str, ...]]:
    """Every subset, smallest first. The empty subset is the unconditioned
    predictor and is the null baseline the others must beat.
    """
    subsets: list[tuple[str, ...]] = []
    for k in range(len(ALL_FEATURES) + 1):
        for combo in combinations(ALL_FEATURES, k):
            subsets.append(combo)
    return subsets


def label(features: tuple[str, ...]) -> str:
    return "+".join(features) if features else "(none)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("db_paths", nargs="+")
    ap.add_argument("--out", default="experiments/e12_feature_ablation")
    ap.add_argument("--delta", type=float, default=0.1,
                    help="Operating miscoverage; the paper's headline configuration.")
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9",
                    help="Split seeds. The split is by WORKFLOW, so seed choice moves "
                         "whole workflows between folds and is a real source of variance.")
    ap.add_argument("--exclude", default="pipeline-check",
                    help="Substring of paths to exclude; the early pipeline-check corpus "
                         "was collected with a harness since corrected and is not part of "
                         "the evaluated corpus.")
    args = ap.parse_args()

    paths: list[Path] = []
    for p in args.db_paths:
        paths.extend(sorted(Path().glob(p)) if any(c in p for c in "*?[") else [Path(p)])
    if args.exclude:
        paths = [p for p in paths if args.exclude not in str(p)]
    paths = sorted(set(paths))

    examples = load_expansions(paths)
    if not examples:
        raise SystemExit("no non-synthetic expansions found -- refusing to train on nothing")

    seeds = [int(s) for s in args.seeds.split(",")]
    subsets = feature_subsets()

    print(f"corpus: {len(examples)} expansions over "
          f"{len({e.run_id for e in examples})} workflows, {len(paths)} stores")
    print(f"delta={args.delta}, seeds={seeds}\n")

    rows = []
    for features in subsets:
        per_seed = []
        for seed in seeds:
            train, cal, test = split_by_workflow(examples, seed=seed)
            eo = ConformalExpansionOracle(target_delta=args.delta, features=features).fit(train)
            eo.calibrate(cal)
            r = eo.evaluate(test)
            r["seed"] = seed
            r["features"] = list(features)
            per_seed.append(r)
            rows.append(r)

        def med(key: str) -> float | None:
            vals = [x[key] for x in per_seed if x[key] is not None]
            return round(statistics.median(vals), 4) if vals else None

        print(f"  {label(features):28s} "
              f"delta={med('empirical_delta')}  "
              f"cov={med('coverage')}  "
              f"|C|={med('mean_set_size')}  "
              f"eps={med('empirical_epsilon')}  "
              f"ctx={med('n_contexts_learned')}")

    # ---- summarise -------------------------------------------------------
    summary = []
    for features in subsets:
        sel = [r for r in rows if tuple(r["features"]) == features]

        def agg(key: str) -> dict:
            vals = [x[key] for x in sel if x[key] is not None]
            if not vals:
                return {"median": None, "min": None, "max": None}
            return {"median": round(statistics.median(vals), 4),
                    "min": round(min(vals), 4), "max": round(max(vals), 4)}

        summary.append({
            "features": list(features),
            "label": label(features),
            "n_seeds": len(sel),
            "empirical_delta": agg("empirical_delta"),
            "coverage": agg("coverage"),
            "mean_set_size": agg("mean_set_size"),
            "empirical_epsilon": agg("empirical_epsilon"),
            "n_contexts_learned": agg("n_contexts_learned"),
        })

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "raw_results.json").write_text(json.dumps(rows, indent=1))
    (out / "summary.json").write_text(json.dumps({
        "git_sha": _shared_git_sha() + ("-dirty" if _shared_git_dirty() else ""),
        "delta": args.delta,
        "seeds": seeds,
        "n_expansions": len(examples),
        "n_workflows": len({e.run_id for e in examples}),
        "source_dbs": [str(p).replace("\\", "/") for p in paths],
        "by_feature_set": summary,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }, indent=1))

    write_manifest(out, experiment="e12_feature_ablation",
                   params={"delta": args.delta, "seeds": seeds,
                           "n_source_dbs": len(paths),
                           "source_dbs": [str(p).replace("\\", "/") for p in paths],
                           "feature_sets": [list(f) for f in subsets]},
                   extra={"n_expansions": len(examples),
                          "n_workflows": len({e.run_id for e in examples})})
    print(f"\nwrote {out / 'summary.json'} and {out / 'raw_results.json'}")


if __name__ == "__main__":
    main()
