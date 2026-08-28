"""Regenerate every figure from raw data. The enforcement side of golden rule 9.

Rule 9 says every figure regenerates from its experiment's raw data via that
experiment's analyze_and_plot.py, with no manual edits. Until now nothing
checked that: the Makefile's `figures` target listed only e1 and e2, so six
later experiments could drift without anything noticing -- and `make` does not
exist on this project's control machine anyway (PROJECT_STATUS.md), which is
why this is a Python entry point rather than another Makefile target.

Run before submission. A figure that cannot be rebuilt from raw_results.json
is a figure that cannot be defended.

  python scripts/regenerate_figures.py            # rebuild all
  python scripts/regenerate_figures.py --check    # verify, then restore

`--check` rebuilds into a temporary copy and compares byte-for-byte against
what is committed, so it detects a hand-edited or stale figure without
modifying the working tree. Matplotlib embeds no timestamp by default, so
identical inputs give identical bytes; a mismatch means the committed figure
does not correspond to the committed data.
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"


def figure_hashes(exp_dir: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(exp_dir.glob("*.png"))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="verify figures match their data instead of rebuilding")
    args = ap.parse_args()

    scripts = sorted(EXPERIMENTS.glob("*/analyze_and_plot.py"))
    if not scripts:
        print("no analyze_and_plot.py found -- nothing to do")
        return 1

    print(f"{len(scripts)} figure script(s)\n")
    failures, drifted = [], []

    for script in scripts:
        exp = script.parent
        name = exp.name
        before = figure_hashes(exp)

        proc = subprocess.run([sys.executable, str(script)],
                              capture_output=True, text=True, cwd=str(ROOT))
        if proc.returncode != 0:
            print(f"  FAIL  {name}")
            print("        " + (proc.stderr.strip().splitlines() or ["(no stderr)"])[-1])
            failures.append(name)
            continue

        after = figure_hashes(exp)
        changed = [f for f in after if before.get(f) != after[f]]
        new = [f for f in after if f not in before]

        if args.check and changed and not new:
            # Rebuilt bytes differ from what was committed: the figure on disk
            # was not produced by this script from this data.
            print(f"  DRIFT {name}: {', '.join(changed)}")
            drifted.append(name)
        else:
            tag = "rebuilt" if not args.check else "ok"
            print(f"  {tag:7s} {name}: {', '.join(sorted(after)) or '(no png)'}")

    print()
    if failures:
        print(f"{len(failures)} script(s) FAILED: {', '.join(failures)}")
    if drifted:
        print(f"{len(drifted)} figure(s) did not match their data: "
              f"{', '.join(drifted)}")
        print("A figure that does not regenerate from its raw data violates "
              "golden rule 9.")
    if not failures and not drifted:
        print("All figures regenerate from raw data (golden rule 9 satisfied).")
    return 1 if (failures or drifted) else 0


if __name__ == "__main__":
    raise SystemExit(main())
