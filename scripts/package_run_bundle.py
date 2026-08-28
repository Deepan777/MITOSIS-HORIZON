#!/usr/bin/env python3
"""Packages the harness + model code into the tarball that gets shipped to
Cloud Shell and to tier nodes, stamping provenance on the way out.

Exists because the run machine is not a git checkout. `git rev-parse` there
returns empty, and golden rule 7's manifest requirement would silently degrade
to a blank git_sha -- a provenance gap that looks identical to a successful
run. Stamping at PACKAGING time, on the machine that does have the repo, is
the only point where the answer is actually known.

  python3 scripts/package_run_bundle.py --out dist/mitosis-src.tgz
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["agents", "src", "configs", "experiments/e0_plasticity", "tests", "pyproject.toml"]


def git_sha() -> str:
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                         cwd=ROOT).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True,
                           cwd=ROOT).stdout.strip()
    if not sha:
        raise RuntimeError("cannot determine git SHA -- refusing to package an unprovenanced bundle")
    return sha + ("-dirty" if dirty else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dist/mitosis-src.tgz")
    args = ap.parse_args()

    sha = git_sha()
    build_info = {
        "git_sha": sha,
        "packaged_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "includes": INCLUDE,
    }
    (ROOT / "agents" / "BUILD_INFO.json").write_text(json.dumps(build_info, indent=1))

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)

    def _filter(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
        skip = ("__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache")
        if any(s in ti.name for s in skip) or ti.name.endswith((".pyc", ".db")):
            return None
        return ti

    with tarfile.open(out, "w:gz") as tar:
        for item in INCLUDE:
            tar.add(ROOT / item, arcname=item, filter=_filter)

    print(json.dumps({
        "out": str(out),
        "bytes": out.stat().st_size,
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        **build_info,
    }, indent=1))


if __name__ == "__main__":
    main()
