"""E3 -- SXO crash-injection harness (M4 gate). For every named crash point,
across many (node, seed) combinations: crash mid-protocol, close and REOPEN
the SQLite connection (real process-restart semantics, not in-memory
survival), retry, and check:

  (i)   duplicated irrevocable effects -- MUST be exactly 0, always
  (ii)  sigma-violation rate between the two attempts' outputs (executor is
        intentionally noisy, simulating LLM non-determinism, at a
        controllable noise level)

This is pure CPU + SQLite -- $0 GCP cost, runs entirely in this sandbox.
"""
from __future__ import annotations

import json
import os
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from analysis.manifest import write_manifest

from mitosis.model.semantics import EmbeddingCosineMetric, sigma_equivalent
from mitosis.scl.commit_log import PersistentCommitLog

# Backend selection (M4). The crash suite is IDENTICAL for both backends on
# purpose: if the SXO guarantee were an artefact of SQLite's single-writer
# file lock rather than of the protocol, running the same 1,920 injections
# against Postgres is what would expose it.
_BACKEND = os.environ.get("MITOSIS_SCL_BACKEND", "sqlite").lower()


def _open_log(db_path):
    if _BACKEND == "postgres":
        from mitosis.scl.postgres_commit_log import PostgresCommitLog
        return PostgresCommitLog()
    return PersistentCommitLog(db_path)
from mitosis.scl.protocol import CRASH_POINTS, ControlledCrash, execute_with_commit_protocol

OUT_DIR = Path(__file__).resolve().parent
N_SEEDS = 40
SIGMA = 0.05  # cosine-distance tolerance
NOISE_LEVELS = [0.0, 0.02, 0.10, 0.30]  # 0.30 is DELIBERATELY above sigma -> should show violations, proving the check isn't vacuous


def noisy_executor_factory(rng: np.random.Generator, noise: float, base_vec: tuple[float, ...]):
    def executor(attempt: int) -> str:
        vec = np.array(base_vec) + rng.normal(scale=noise, size=len(base_vec))
        return json.dumps(vec.tolist())
    return executor


def run_one(seed: int, crash_point: str | None, noise: float, side_effect_class: str) -> dict:
    rng = np.random.default_rng(seed)
    base_vec = tuple(rng.normal(size=4).tolist())
    run_id = f"run-{seed}-{crash_point}-{noise}-{side_effect_class}"
    node_id = 0
    db_path = Path(tempfile.mkdtemp()) / "commit_log.db"

    executor = noisy_executor_factory(rng, noise, base_vec)

    crashed = False
    log = _open_log(db_path)
    try:
        execute_with_commit_protocol(log, run_id, node_id, "coder", side_effect_class, executor, crash_point=crash_point)
    except ControlledCrash:
        crashed = True
    finally:
        log.close()  # simulates process death: connection is really gone

    # "Restart": brand new connection object against the SAME file.
    log2 = _open_log(db_path)
    try:
        result = execute_with_commit_protocol(log2, run_id, node_id, "coder", side_effect_class, executor, crash_point=None)
        n_applied = log2.n_applied_effects(run_id)
        all_outputs = log2.all_executions(run_id, node_id)
    finally:
        log2.close()

    duplicate_effect = side_effect_class == "irrevocable" and n_applied > 1

    sigma_violation = False
    if len(all_outputs) >= 2:
        metric = EmbeddingCosineMetric(embed=lambda s: tuple(json.loads(s)))
        a, b = all_outputs[0], all_outputs[-1]
        sigma_violation = not sigma_equivalent(metric, a, b, SIGMA)

    return {
        "seed": seed, "crash_point": crash_point, "noise": noise, "side_effect_class": side_effect_class,
        "crashed": crashed, "duplicate_effect": duplicate_effect, "sigma_violation": sigma_violation,
        "n_applied_effects": n_applied if side_effect_class == "irrevocable" else None,
        "n_execution_attempts": len(all_outputs),
    }


def main() -> None:
    rows = []
    for side_effect_class in ("irrevocable", "pure"):
        for crash_point in (None, *CRASH_POINTS):
            for noise in NOISE_LEVELS:
                for seed in range(N_SEEDS):
                    rows.append(run_one(seed, crash_point, noise, side_effect_class))

    out_path = OUT_DIR / "raw_results.json"
    out_path.write_text(json.dumps(rows, indent=2))

    total_duplicates = sum(1 for r in rows if r["duplicate_effect"])
    print(f"Total runs: {len(rows)}")
    print(f"Total duplicated irrevocable effects: {total_duplicates}  (MUST be 0)")

    print("\n--- sigma-violation rate by noise level (pooled over crash points) ---")
    for noise in NOISE_LEVELS:
        subset = [r for r in rows if r["noise"] == noise and r["n_execution_attempts"] >= 2]
        if not subset:
            continue
        rate = sum(r["sigma_violation"] for r in subset) / len(subset)
        print(f"  noise={noise:.2f}: sigma-violation rate = {rate:.3f}  (n={len(subset)}, sigma={SIGMA})")

    print("\n--- per-crash-point breakdown (irrevocable side effects only) ---")
    for cp in (None, *CRASH_POINTS):
        subset = [r for r in rows if r["crash_point"] == cp and r["side_effect_class"] == "irrevocable"]
        dup = sum(r["duplicate_effect"] for r in subset)
        crashed_n = sum(r["crashed"] for r in subset)
        print(f"  crash_point={str(cp):16s} n={len(subset):4d}  crashed={crashed_n:4d}  duplicated_effects={dup}")

    print(f"\nWrote {len(rows)} rows to {out_path}")
    write_manifest(OUT_DIR, experiment="e3_sxo_crash",
                    params={"n_seeds": N_SEEDS, "sigma": SIGMA, "noise_levels": NOISE_LEVELS,
                            "crash_points": list(CRASH_POINTS)})
    print("\n--- M4 GATE VERDICT ---")
    print(f"Zero duplicated irrevocable effects across every phase boundary: "
          f"{'PASS' if total_duplicates == 0 else 'FAIL'}")
    low_noise_violations = [r for r in rows if r["noise"] == 0.0 and r["n_execution_attempts"] >= 2 and r["sigma_violation"]]
    print(f"No sigma-violations at noise=0.0 (sanity check): "
          f"{'PASS' if len(low_noise_violations) == 0 else 'FAIL'} ({len(low_noise_violations)} violations)")
    high_noise_subset = [r for r in rows if r["noise"] == 0.30 and r["n_execution_attempts"] >= 2]
    high_noise_violation_rate = sum(r["sigma_violation"] for r in high_noise_subset) / max(len(high_noise_subset), 1)
    print(f"Sigma check is NOT vacuous -- noise=0.30 (above sigma={SIGMA}) shows violations: "
          f"{'PASS' if high_noise_violation_rate > 0.5 else 'FAIL'} (rate={high_noise_violation_rate:.3f})")


if __name__ == "__main__":
    main()
