"""Manifest writer -- CLAUDE.md rule 7: every real experiment writes one
alongside its raw_results.json. Captures enough to answer "can this be
reproduced and does the environment match" without any network calls.
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path


def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return "unknown (not a git repo or git unavailable)"


# Generated artefacts. Whether these differ from HEAD says nothing about
# whether the CODE that produced a result is committed, and counting them
# makes `git_dirty` unusable in practice: writing one experiment's manifest
# dirties the tree for every experiment that runs after it in the same batch,
# so a clean checkout re-running every experiment would mark all but the first
# as dirty. What rule 7 needs to record is the provenance of the SOURCE.
_GENERATED_SUFFIXES = ("manifest.json", "raw_results.json", "summary.json",
                       "figure_summary.json", ".png", ".pdf")


def _is_generated(path: str) -> bool:
    return path.endswith(_GENERATED_SUFFIXES)


def git_dirty() -> bool:
    """True if uncommitted SOURCE changes exist.

    Generated artefacts are excluded (see above). A result whose git_dirty is
    False can be attributed to exactly the code at git_sha; one whose value is
    True cannot, and RESULTS.md must say so.
    """
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout
    except Exception:
        return True  # unknown -> assume dirty, the safer default

    for line in out.splitlines():
        # Porcelain v1: 2 status chars, a space, then the path. Renames render
        # as "old -> new"; the destination is what matters.
        path = line[3:].strip().strip('"')
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        if path and not _is_generated(path):
            return True
    return False


def write_manifest(out_dir: Path, *, experiment: str, params: dict,
                   extra: dict | None = None, filename: str = "manifest.json") -> Path:
    """Write a rule-7 manifest.

    `filename` exists because a directory may host more than one analysis.
    experiments/e6_ablations/ holds three scripts -- the ablation itself, the
    gamma/delta sweep, and the significance analysis -- and with a fixed
    "manifest.json" each silently overwrote the previous one's provenance, so
    whichever ran last was the only one on record. Distinct names keep all
    three. Directories with a single script keep the default and are unchanged.
    """
    manifest = {
        "experiment": experiment,
        "git_sha": git_sha(),
        "git_dirty": git_dirty(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "params": params,
        "extra": extra or {},
    }
    path = Path(out_dir) / filename
    path.write_text(json.dumps(manifest, indent=2))
    return path
