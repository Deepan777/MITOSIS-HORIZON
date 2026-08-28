#!/usr/bin/env python3
"""E7 / M8: scale-out simulation.

Does HORIZON's advantage survive as the substrate grows? The concern is
concrete and not rhetorical: HORIZON's benefit comes from reserving capacity
ahead of predicted expansion, and on a large substrate a structure-oblivious
scheduler gets more places to put work, so it thrashes its per-node caches
less. If the advantage is purely "small cluster, hot cache", it should shrink
toward 1.0 as nodes are added -- and that would materially weaken the paper's
claim.

Run at the zeta/p_bar MEASURED in M0 for the 7B on a T4 (9.69), i.e. inside
the regime where the mechanism is supposed to matter. Running a scale study
at zeta/p_bar = 0.25 would show nothing scaling because nothing is happening.

Pure simulation, $0 (CLAUDE.md: M8 is explicitly no-GCP).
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
MEASURED_RATIO = 9.69          # 7B on T4, from M0 (m0-gpu-045313)
NODE_COUNTS = [1, 2, 3, 6, 12, 24]
SEEDS = list(range(10))
RESIDENCY_CAPACITY = 2
K = 3
GAMMA = 0.5
# Measured in M2 (e8_eo_calibration) at target delta = 0.1.
EO_EPSILON, EO_DELTA = 0.188, 0.088


def estimate_p_bar(kernel, n=4000) -> float:
    rng = np.random.default_rng(999)
    d = []
    for _ in range(n):
        for lbl in kernel.sample_fragment(Role.PLANNER, depth=1, rng=rng).node_labels:
            d.append(lbl.demand.total_wall_s_estimate)
    return float(np.mean(d)) if d else 1.0


def main() -> None:
    classes = [f"model-{i}" for i in range(K)]
    kernel = SyntheticKernel(entropy_bits_target=1.6, max_children=4, max_depth=7,
                             model_switch_prob=0.65, model_classes=tuple(classes))
    p_bar = estimate_p_bar(kernel)
    zeta = MEASURED_RATIO * p_bar
    print(f"p_bar={p_bar:.3f}s  zeta={zeta:.2f}s  (measured zeta/p_bar={MEASURED_RATIO})\n")

    rows = []
    print(f"{'nodes':>6} {'oblivious':>12} {'horizon':>10} {'speedup':>8}")
    for n_nodes in NODE_COUNTS:
        obl, hor = [], []
        for seed in SEEDS:
            w = sample_workflow(kernel, run_id=f"scale{n_nodes}-s{seed}", seed=seed)
            if w.pwg.n_nodes() < 4:
                continue

            sub_o = build_substrate(n_nodes, classes, zeta, RESIDENCY_CAPACITY)
            r_o = run_workflow(w, sub_o, StructureObliviousLRU(RESIDENCY_CAPACITY), seed=seed)

            sub_h = build_substrate(n_nodes, classes, zeta, RESIDENCY_CAPACITY)
            hz = HorizonScheduler(gamma=GAMMA, residency_capacity=RESIDENCY_CAPACITY,
                                  fallback=StructureObliviousLRU(RESIDENCY_CAPACITY))
            pred = SyntheticStructuralPredictor(epsilon=EO_EPSILON, delta=EO_DELTA,
                                                model_classes=tuple(classes))
            r_h = run_workflow(w, sub_h, hz, seed=seed, predictor=pred)

            obl.append(r_o.makespan)
            hor.append(r_h.makespan)
            rows.append({"n_nodes": n_nodes, "seed": seed, "zeta": zeta, "p_bar": p_bar,
                         "measured_ratio": MEASURED_RATIO,
                         "oblivious_makespan": r_o.makespan, "horizon_makespan": r_h.makespan,
                         "oblivious_zeta_paid": r_o.total_zeta_paid,
                         "horizon_zeta_paid": r_h.total_zeta_paid,
                         "n_workflow_nodes": w.pwg.n_nodes()})

        mo, mh = float(np.median(obl)), float(np.median(hor))
        print(f"{n_nodes:6d} {mo:12.2f} {mh:10.2f} {mo / mh:8.2f}x")

    speeds = {}
    for n_nodes in NODE_COUNTS:
        sel = [r for r in rows if r["n_nodes"] == n_nodes]
        speeds[n_nodes] = (float(np.median([r["oblivious_makespan"] for r in sel])) /
                           float(np.median([r["horizon_makespan"] for r in sel])))

    print("\n--- does the advantage survive scale-out? ---")
    lo, hi = speeds[NODE_COUNTS[0]], speeds[NODE_COUNTS[-1]]
    print(f"  {NODE_COUNTS[0]} node(s): {lo:.2f}x   ->   {NODE_COUNTS[-1]} nodes: {hi:.2f}x")
    if hi >= lo * 0.8:
        print("  Advantage PERSISTS at scale (>=80% of the small-substrate speedup retained).")
    else:
        print("  Advantage DECAYS with scale -- report this plainly; it would mean the")
        print("  benefit is substantially a small-cluster cache effect.")

    (OUT / "raw_results.json").write_text(json.dumps({
        "measured_ratio": MEASURED_RATIO, "node_counts": NODE_COUNTS, "seeds": SEEDS,
        "k": K, "gamma": GAMMA, "eo_epsilon": EO_EPSILON, "eo_delta": EO_DELTA,
        "p_bar": p_bar, "zeta": zeta,
        "speedup_by_nodes": {str(k): round(v, 4) for k, v in speeds.items()},
        "rows": rows,
    }, indent=2))
    print(f"\nWrote {len(rows)} rows to {OUT / 'raw_results.json'}")
    write_manifest(OUT, experiment="e7_scale_sim",
                   params={"node_counts": NODE_COUNTS, "seeds": SEEDS,
                           "measured_ratio": MEASURED_RATIO, "gamma": GAMMA})


if __name__ == "__main__":
    main()
