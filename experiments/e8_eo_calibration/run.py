#!/usr/bin/env python3
"""M2: trains the real Expansion Oracle on M0's corpus and MEASURES the two
quantities Theorem 2 is stated in terms of -- calibration error epsilon and
miscoverage delta.

Until now both were parameters the simulator set by construction
(sim/predictor.py). This is the first time either is a measurement.

  python3 experiments/e8_eo_calibration/run.py runs/**/m0_real.db
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.manifest import git_dirty as _shared_git_dirty  # noqa: E402
from analysis.manifest import git_sha as _shared_git_sha  # noqa: E402
from analysis.manifest import write_manifest  # noqa: E402

from mitosis.eo.conformal import ConformalExpansionOracle  # noqa: E402
from mitosis.eo.corpus import load_expansions, split_by_workflow  # noqa: E402


def git_sha() -> str:
    """Provenance string for summary.json.

    Delegates to analysis/manifest.py rather than re-deriving dirtiness, which
    this function used to do by treating ANY porcelain output as dirty --
    including other experiments' regenerated manifests and figures. That marked
    a result dirty whenever it was produced during a batch re-run from a clean
    commit. See analysis/manifest.git_dirty for why generated artefacts are
    excluded.
    """
    return _shared_git_sha() + ("-dirty" if _shared_git_dirty() else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("db_paths", nargs="+")
    ap.add_argument("--out", default="experiments/e8_eo_calibration")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deltas", default="0.05,0.1,0.2,0.3")
    args = ap.parse_args()

    paths = []
    for p in args.db_paths:
        paths.extend(sorted(Path().glob(p)) if any(c in p for c in "*?[") else [Path(p)])

    examples = load_expansions(paths)
    if not examples:
        raise SystemExit("no non-synthetic expansions found -- refusing to train on nothing")

    train, cal, test = split_by_workflow(examples, seed=args.seed)
    print(f"corpus: {len(examples)} expansions over "
          f"{len({e.run_id for e in examples})} workflows")
    print(f"split (by workflow): train={len(train)} calib={len(cal)} test={len(test)}")

    results = []
    for d in [float(x) for x in args.deltas.split(",")]:
        eo = ConformalExpansionOracle(target_delta=d).fit(train)
        eo.calibrate(cal)
        r = eo.evaluate(test)
        results.append(r)
        print(f"\n  target delta = {d}")
        print(f"    empirical delta   = {r['empirical_delta']}   (coverage {r['coverage']})")
        print(f"    empirical epsilon = {r['empirical_epsilon']}")
        print(f"    mean |C_delta(v)| = {r['mean_set_size']}  (median {r['median_set_size']})")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "git_sha": git_sha(),
        "seed": args.seed,
        "n_expansions": len(examples),
        "n_workflows": len({e.run_id for e in examples}),
        "n_train": len(train), "n_calib": len(cal), "n_test": len(test),
        "source_dbs": [str(p).replace("\\", "/") for p in paths],
        "results": results,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out / "summary.json").write_text(json.dumps(manifest, indent=1))
    print(f"\nwrote {out / 'summary.json'}")

    # Rule 7 proper. summary.json carries this experiment's own provenance
    # fields, but it predates analysis/manifest.py and so recorded no
    # git_dirty, python_version or platform -- and e8 was the one experiment
    # in the repo with no manifest.json at all, which is exactly the gap rule 7
    # exists to close.
    write_manifest(out, experiment="e8_eo_calibration",
                   params={"seed": args.seed,
                           "deltas": [float(x) for x in args.deltas.split(",")],
                           "n_source_dbs": len(paths),
                           "source_dbs": [str(p).replace("\\", "/") for p in paths]},
                   extra={"n_expansions": len(examples),
                          "n_workflows": len({e.run_id for e in examples}),
                          "n_train": len(train), "n_calib": len(cal),
                          "n_test": len(test)})
    print(f"wrote {out / 'manifest.json'}")


if __name__ == "__main__":
    main()
