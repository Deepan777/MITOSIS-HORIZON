#!/usr/bin/env python3
"""M6 + M7: every baseline against HORIZON, at the REAL zeta/p_bar measured in
M0 rather than at an assumed ratio.

This is the difference between this experiment and e1_zeta_sweep. E1 swept
zeta/p_bar as a free parameter to trace Theorem 1's shape. Here the ratio is
pinned to values that were MEASURED on real hardware in M0:

    9.69  -- 7B on an NVIDIA T4      (zeta 45.27s / p_bar 4.67s)
    1.13  -- 1.5B on the same T4     (zeta  2.77s / p_bar 2.45s)
    0.25  -- 1.5B on e2-standard-4   (zeta  2.51s / p_bar 10.12s)

Reporting all three is the point. M0 established that zeta/p_bar is a property
of the (model size, hardware) PAIR, and only one of the three configurations
sits in the regime Theorem 1 targets. An evaluation that quoted only the
favourable point would be describing a best case as if it were typical.

BASELINE FAIRNESS (CLAUDE.md golden rule 10). BeladyOptimalCache is
clairvoyant and is expected to be hard to beat; it is included precisely
because it can beat HORIZON. If HORIZON beats LRU/FIFO/LFU but not Belady,
the honest reading is that the gain is available to any sufficiently good
cache policy and does not require anticipation -- and this experiment is
designed to be able to say that.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from analysis.manifest import write_manifest

from mitosis.baselines.schedulers import (
    BeladyOptimalCache,
    FIFOCacheScheduler,
    LFUCacheScheduler,
    LRUCacheScheduler,
    RandomPlacementLRU,
)
from mitosis.model.kernel import SyntheticKernel
from mitosis.model.types import Role
from mitosis.sim.engine import run_workflow
from mitosis.sim.predictor import SyntheticStructuralPredictor
from mitosis.sim.schedulers import HorizonScheduler, PrewarmAllOracle, StructureObliviousLRU
from mitosis.sim.substrate_factory import build_substrate
from mitosis.sim.workload import sample_workflow

OUT_DIR = Path(__file__).resolve().parent
SEEDS = list(range(10))
N_SUBSTRATE_NODES = 3
RESIDENCY_CAPACITY = 2
K = 3
GAMMA = 0.5  # same as e2_epsilon_sweep, for comparability
MODEL_CLASSES = [f"model-{i}" for i in range(K)]

# (label, zeta/p_bar, provenance) -- every ratio traceable to an M0 run.
MEASURED_REGIMES = [
    ("gpu_7b", 9.69, "7B on NVIDIA T4: zeta=45.27s p_bar=4.67s (m0-gpu-045313)"),
    ("gpu_1p5b", 1.13, "1.5B on NVIDIA T4: zeta=2.77s p_bar=2.45s (m0-gpu-041654)"),
    ("regional_1p5b", 0.25, "1.5B on e2-standard-4: zeta=2.51s p_bar=10.12s (m0-regional-105828)"),
]

# EO calibration measured in M2 (experiments/e8_eo_calibration). Using the
# REAL numbers instead of a chosen epsilon/delta is what connects this
# evaluation to the trained oracle rather than to a hypothetical one.
EO_DELTA = 0.1
EO_EPSILON = 0.188


def estimate_p_bar(kernel: SyntheticKernel, n_samples: int = 4000) -> float:
    rng = np.random.default_rng(999)
    demands = []
    for _ in range(n_samples):
        frag = kernel.sample_fragment(Role.PLANNER, depth=1, rng=rng)
        for lbl in frag.node_labels:
            demands.append(lbl.demand.total_wall_s_estimate)
    return float(np.mean(demands)) if demands else 1.0


def model_sequence(workflow) -> list[str]:
    """The request order Belady needs.

    Taken from the PWG's own node ids in order, so the oracle sees exactly the
    sequence the other policies face. The PWG stores labels on a networkx
    graph, so nodes are read via pwg.g.nodes and pwg.label(), not a dict.

    This is a LOWER BOUND on what a true offline optimum would see: the sim's
    actual execution order depends on scheduling, so Belady here is optimal
    with respect to the graph order rather than the realised order. That makes
    it a slightly weaker oracle than the ideal, which is the conservative
    direction -- it cannot flatter MITOSIS by being accidentally too weak in
    the other sense.
    """
    return [workflow.pwg.label(nid).model_class for nid in sorted(workflow.pwg.g.nodes)]


def build_scheduler(name: str, workflow):
    if name == "horizon":
        # gamma and the explicit fallback lane match e2_epsilon_sweep exactly,
        # so this evaluation is comparable to the Theorem 2 validation rather
        # than being a differently-tuned HORIZON.
        return (
            HorizonScheduler(gamma=GAMMA, residency_capacity=RESIDENCY_CAPACITY,
                             fallback=StructureObliviousLRU(RESIDENCY_CAPACITY)),
            SyntheticStructuralPredictor(epsilon=EO_EPSILON, delta=EO_DELTA,
                                         model_classes=tuple(MODEL_CLASSES)),
        )
    if name == "structure_oblivious_lru":
        return StructureObliviousLRU(RESIDENCY_CAPACITY), None
    if name == "lru":
        return LRUCacheScheduler(residency_capacity=RESIDENCY_CAPACITY), None
    if name == "fifo":
        return FIFOCacheScheduler(residency_capacity=RESIDENCY_CAPACITY), None
    if name == "lfu":
        return LFUCacheScheduler(residency_capacity=RESIDENCY_CAPACITY), None
    if name == "random_placement_lru":
        return RandomPlacementLRU(residency_capacity=RESIDENCY_CAPACITY, seed=0), None
    if name == "belady_oracle":
        return BeladyOptimalCache(residency_capacity=RESIDENCY_CAPACITY,
                                  future=model_sequence(workflow)), None
    if name == "prewarm_all_oracle":
        return PrewarmAllOracle(), None
    raise ValueError(name)


SCHEDULERS = ["horizon", "structure_oblivious_lru", "lru", "fifo", "lfu",
              "random_placement_lru", "belady_oracle", "prewarm_all_oracle"]


def main() -> None:
    model_classes = MODEL_CLASSES
    kernel = SyntheticKernel(entropy_bits_target=1.6, max_children=4, max_depth=7,
                             model_switch_prob=0.65, model_classes=tuple(model_classes))
    p_bar = estimate_p_bar(kernel)
    print(f"kernel p_bar = {p_bar:.4f}s   (zeta derived per regime from MEASURED ratios)\n")

    rows = []
    for regime, ratio, provenance in MEASURED_REGIMES:
        zeta = ratio * p_bar
        per_sched: dict[str, list[float]] = {s: [] for s in SCHEDULERS}
        for seed in SEEDS:
            w = sample_workflow(kernel, run_id=f"{regime}-s{seed}", seed=seed)
            if w.pwg.n_nodes() < 4:
                continue
            for name in SCHEDULERS:
                sub = build_substrate(N_SUBSTRATE_NODES, model_classes, zeta, RESIDENCY_CAPACITY)
                sched, pred = build_scheduler(name, w)
                if name == "prewarm_all_oracle":
                    sched.prewarm(sub, model_classes)
                res = run_workflow(w, sub, sched, seed=seed, predictor=pred)
                per_sched[name].append(res.makespan)
                rows.append({
                    "regime": regime, "measured_zeta_over_p_bar": ratio, "provenance": provenance,
                    "scheduler": name, "seed": seed, "zeta": zeta, "p_bar": p_bar,
                    "makespan": res.makespan, "total_zeta_paid": res.total_zeta_paid,
                    "n_nodes": w.pwg.n_nodes(),
                })

        base = float(np.median(per_sched["structure_oblivious_lru"]))
        print(f"--- regime {regime}: measured zeta/p_bar = {ratio}  (zeta={zeta:.2f}s)")
        print(f"    {provenance}")
        for name in SCHEDULERS:
            vals = per_sched[name]
            if not vals:
                continue
            med = float(np.median(vals))
            # Speedup relative to the structure-oblivious baseline, which is
            # "ALG" in Theorem 1. >1 means faster than that baseline.
            print(f"      {name:26s} median makespan {med:9.2f}s   "
                  f"speedup vs oblivious {base / med:5.2f}x")
        print()

    (OUT_DIR / "raw_results.json").write_text(json.dumps({
        "regimes": [{"name": r, "ratio": v, "provenance": p} for r, v, p in MEASURED_REGIMES],
        "schedulers": SCHEDULERS, "seeds": SEEDS, "k": K,
        "residency_capacity": RESIDENCY_CAPACITY, "n_substrate_nodes": N_SUBSTRATE_NODES,
        "eo_epsilon": EO_EPSILON, "eo_delta": EO_DELTA, "p_bar": p_bar, "rows": rows,
    }, indent=2))
    print(f"Wrote {len(rows)} rows to {OUT_DIR / 'raw_results.json'}")
    write_manifest(OUT_DIR, experiment="e6_ablations",
                   params={"regimes": [r for r, _, _ in MEASURED_REGIMES], "seeds": SEEDS,
                           "schedulers": SCHEDULERS, "eo_epsilon": EO_EPSILON,
                           "eo_delta": EO_DELTA, "k": K})


if __name__ == "__main__":
    main()
