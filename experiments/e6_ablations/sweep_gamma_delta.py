#!/usr/bin/env python3
"""M7 remainder: the gamma sweep and the delta sweep from cost_model.md sec 4.

E1 swept zeta/p_bar and E2 swept epsilon, so the two axes still unexamined are
gamma (how much capacity may be held speculatively) and delta (the oracle's
miscoverage). Both appear in Theorem 2's bound, so leaving them unswept means
part of the bound was never exercised.

The question that makes gamma worth sweeping: is there an INTERIOR optimum?
Too little gamma and anticipation cannot reserve enough to hide zeta; too much
and speculation crowds out real work, which is exactly the failure the cap
exists to prevent. A monotone curve would mean the cap is doing nothing and
should be dropped from the paper; an interior optimum means it is load-bearing.

The delta sweep is anchored on M2's MEASURED value (0.088 at target 0.1) so
the operating point is marked on a curve rather than asserted in prose.

Pure simulation, $0.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from analysis.manifest import write_manifest

from mitosis.model.kernel import SyntheticKernel
from mitosis.model.types import Role
from mitosis.sim.engine import run_workflow
from mitosis.sim.predictor import SyntheticStructuralPredictor
from mitosis.sim.schedulers import HorizonScheduler, StructureObliviousLRU
from mitosis.sim.substrate_factory import build_substrate
from mitosis.sim.workload import sample_workflow

OUT = Path(__file__).resolve().parent
MEASURED_RATIO = 9.69
GAMMAS = [0.1, 0.25, 0.5, 0.75, 1.0]
DELTAS = [0.0, 0.088, 0.2, 0.4]     # 0.088 is M2's measured value
MEASURED_DELTA = 0.088
MEASURED_EPSILON = 0.188
SEEDS = list(range(10))
N_NODES, RESIDENCY_CAPACITY, K = 3, 2, 3


def estimate_p_bar(kernel, n=4000) -> float:
    rng = np.random.default_rng(999)
    d = [lbl.demand.total_wall_s_estimate
         for _ in range(n)
         for lbl in kernel.sample_fragment(Role.PLANNER, depth=1, rng=rng).node_labels]
    return float(np.mean(d)) if d else 1.0


def run_point(kernel, classes, zeta, gamma, delta, epsilon):
    spans = []
    for seed in SEEDS:
        w = sample_workflow(kernel, run_id=f"g{gamma}d{delta}s{seed}", seed=seed)
        if w.pwg.n_nodes() < 4:
            continue
        sub = build_substrate(N_NODES, classes, zeta, RESIDENCY_CAPACITY)
        hz = HorizonScheduler(gamma=gamma, residency_capacity=RESIDENCY_CAPACITY,
                              fallback=StructureObliviousLRU(RESIDENCY_CAPACITY))
        pred = SyntheticStructuralPredictor(epsilon=epsilon, delta=delta,
                                            model_classes=tuple(classes))
        spans.append(run_workflow(w, sub, hz, seed=seed, predictor=pred).makespan)
    return float(np.median(spans))


def main() -> None:
    classes = [f"model-{i}" for i in range(K)]
    kernel = SyntheticKernel(entropy_bits_target=1.6, max_children=4, max_depth=7,
                             model_switch_prob=0.65, model_classes=tuple(classes))
    p_bar = estimate_p_bar(kernel)
    zeta = MEASURED_RATIO * p_bar

    baseline = []
    for seed in SEEDS:
        w = sample_workflow(kernel, run_id=f"base-s{seed}", seed=seed)
        if w.pwg.n_nodes() < 4:
            continue
        sub = build_substrate(N_NODES, classes, zeta, RESIDENCY_CAPACITY)
        baseline.append(run_workflow(w, sub, StructureObliviousLRU(RESIDENCY_CAPACITY),
                                     seed=seed).makespan)
    base = float(np.median(baseline))
    print(f"p_bar={p_bar:.2f}s zeta={zeta:.2f}s  oblivious baseline={base:.2f}s\n")

    rows = []
    print("--- gamma sweep (delta and epsilon fixed at M2's MEASURED values) ---")
    for g in GAMMAS:
        med = run_point(kernel, classes, zeta, g, MEASURED_DELTA, MEASURED_EPSILON)
        rows.append({"sweep": "gamma", "gamma": g, "delta": MEASURED_DELTA,
                     "epsilon": MEASURED_EPSILON, "median_makespan": med,
                     "speedup_vs_oblivious": base / med})
        print(f"  gamma={g:4.2f}  median makespan {med:9.2f}s   speedup {base / med:5.2f}x")

    best = max((r for r in rows if r["sweep"] == "gamma"), key=lambda r: r["speedup_vs_oblivious"])
    interior = GAMMAS[0] < best["gamma"] < GAMMAS[-1]
    print(f"  -> best gamma = {best['gamma']} ({best['speedup_vs_oblivious']:.2f}x); "
          f"{'INTERIOR optimum: the cap is load-bearing' if interior else 'optimum at an endpoint: the cap may not be doing work'}")

    print("\n--- delta sweep (gamma fixed at the best above, epsilon MEASURED) ---")
    for d in DELTAS:
        med = run_point(kernel, classes, zeta, best["gamma"], d, MEASURED_EPSILON)
        tag = "  <- M2 MEASURED" if abs(d - MEASURED_DELTA) < 1e-9 else ""
        rows.append({"sweep": "delta", "gamma": best["gamma"], "delta": d,
                     "epsilon": MEASURED_EPSILON, "median_makespan": med,
                     "speedup_vs_oblivious": base / med})
        print(f"  delta={d:5.3f}  median makespan {med:9.2f}s   speedup {base / med:5.2f}x{tag}")

    (OUT / "raw_gamma_delta.json").write_text(json.dumps({
        "measured_ratio": MEASURED_RATIO, "gammas": GAMMAS, "deltas": DELTAS,
        "measured_delta": MEASURED_DELTA, "measured_epsilon": MEASURED_EPSILON,
        "seeds": SEEDS, "oblivious_baseline": base, "p_bar": p_bar, "zeta": zeta,
        "best_gamma": best["gamma"], "gamma_optimum_is_interior": interior,
        "rows": rows,
    }, indent=2))
    print(f"\nWrote {len(rows)} rows to {OUT / 'raw_gamma_delta.json'}")
    write_manifest(OUT, experiment="e6_gamma_delta_sweep",
                   filename="manifest_gamma_delta.json",
                   params={"gammas": GAMMAS, "deltas": DELTAS, "seeds": SEEDS,
                           "measured_ratio": MEASURED_RATIO,
                           "measured_delta": MEASURED_DELTA,
                           "measured_epsilon": MEASURED_EPSILON})


if __name__ == "__main__":
    main()
