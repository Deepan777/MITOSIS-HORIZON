"""E2 -- Theorem 2 validation: HORIZON(gamma)'s consistency-robustness
envelope. Sweeps predictor calibration error epsilon in [0,1] at fixed
gamma, delta, k, zeta/p_bar; miscoverage delta is swept separately.
Pure simulation, $0 GCP cost (M1 in the plan).

Both arms must hold:
  consistency: HORIZON/OPT -> ~1 as epsilon -> 0
  robustness : HORIZON/OPT stays within a constant factor of
               StructureObliviousLRU/OPT as epsilon -> 1 (never catastrophically worse)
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
from mitosis.sim.schedulers import HorizonScheduler, PrewarmAllOracle, StructureObliviousLRU
from mitosis.sim.substrate_factory import build_substrate
from mitosis.sim.workload import sample_workflow

OUT_DIR = Path(__file__).resolve().parent
EPSILONS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
DELTAS = [0.05, 0.1, 0.2]
FIXED_RATIO = 1.0   # zeta approx p_bar -- see NOTE below
# NOTE (honest limitation, keep in the paper): HorizonScheduler as
# implemented reserves ONE level ahead -- it starts pre-warming a child's
# target the instant the PARENT starts, so it can hide at most the parent's
# OWN service time p_v worth of zeta. When zeta >> p_bar (e.g. the
# zeta/p_bar=10 regime used in e1_zeta_sweep), a single level of lookahead
# cannot fully hide setup cost even with a PERFECT predictor, so the
# consistency arm (ratio -> 1 as epsilon -> 0) only shows cleanly near
# zeta/p_bar ~ O(1). Realising the full Theorem 2 envelope at large
# zeta/p_bar requires multi-level (recursive) anticipation -- reserving
# against the GRANDPARENT's start, not just the parent's -- which is future
# work for M3's real ARB (see Part 4, M3 in the Claude Code prompt pack).
# This experiment deliberately picks the regime where the implemented
# mechanism's claim is actually testable, and says so.
K = 3
GAMMA = 0.5
SEEDS = list(range(15))
N_SUBSTRATE_NODES = 3
RESIDENCY_CAPACITY = 2


def estimate_p_bar(kernel: SyntheticKernel, n_samples: int = 4000) -> float:
    rng = np.random.default_rng(999)
    demands = []
    for _ in range(n_samples):
        frag = kernel.sample_fragment(Role.PLANNER, depth=1, rng=rng)
        for lbl in frag.node_labels:
            demands.append(lbl.demand.total_wall_s_estimate)
    return float(np.mean(demands)) if demands else 1.0


def main() -> None:
    model_classes = [f"model-{i}" for i in range(K)]
    probe_kernel = SyntheticKernel(entropy_bits_target=1.6, max_children=4, max_depth=7,
                                    model_switch_prob=0.65, model_classes=tuple(model_classes))
    p_bar = estimate_p_bar(probe_kernel)
    zeta = FIXED_RATIO * p_bar
    print(f"p_bar={p_bar:.3f}s  zeta={zeta:.3f}s  (fixed zeta/p_bar={FIXED_RATIO}, k={K}, gamma={GAMMA})")

    rows = []
    for delta in DELTAS:
        for eps in EPSILONS:
            for seed in SEEDS:
                kernel = SyntheticKernel(entropy_bits_target=1.6, max_children=4, max_depth=7,
                                          model_switch_prob=0.65, model_classes=tuple(model_classes))
                w = sample_workflow(kernel, run_id=f"e{eps}_d{delta}_s{seed}", seed=seed)
                if w.pwg.n_nodes() < 4:
                    continue

                sub_opt = build_substrate(N_SUBSTRATE_NODES, model_classes, zeta, RESIDENCY_CAPACITY)
                res_opt = run_workflow(w, sub_opt, PrewarmAllOracle(), seed=seed)
                if res_opt.makespan <= 0:
                    continue

                sub_alg = build_substrate(N_SUBSTRATE_NODES, model_classes, zeta, RESIDENCY_CAPACITY)
                res_alg = run_workflow(w, sub_alg, StructureObliviousLRU(RESIDENCY_CAPACITY), seed=seed)

                sub_hz = build_substrate(N_SUBSTRATE_NODES, model_classes, zeta, RESIDENCY_CAPACITY)
                predictor = SyntheticStructuralPredictor(epsilon=eps, delta=delta, model_classes=tuple(model_classes))
                hz = HorizonScheduler(gamma=GAMMA, residency_capacity=RESIDENCY_CAPACITY,
                                       fallback=StructureObliviousLRU(RESIDENCY_CAPACITY))
                res_hz = run_workflow(w, sub_hz, hz, seed=seed, predictor=predictor)

                rows.append({
                    "epsilon": eps, "delta": delta, "seed": seed, "k": K, "gamma": GAMMA,
                    "zeta": zeta, "p_bar": p_bar, "n_nodes": w.pwg.n_nodes(),
                    "horizon_makespan": res_hz.makespan, "alg_makespan": res_alg.makespan,
                    "opt_makespan": res_opt.makespan,
                    "horizon_over_opt": res_hz.makespan / res_opt.makespan,
                    "alg_over_opt": res_alg.makespan / res_opt.makespan,
                    "hit_rate": res_hz.n_hits / max(res_hz.n_predictions, 1),
                    "n_predictions": res_hz.n_predictions,
                })
            hz_ratios = [r["horizon_over_opt"] for r in rows if r["epsilon"] == eps and r["delta"] == delta]
            if hz_ratios:
                print(f"delta={delta:.2f} epsilon={eps:.2f} -> median HORIZON/OPT = {np.median(hz_ratios):.3f} (n={len(hz_ratios)})")

    out_path = OUT_DIR / "raw_results.json"
    out_path.write_text(json.dumps({
        "p_bar": p_bar, "zeta": zeta, "fixed_ratio": FIXED_RATIO, "k": K, "gamma": GAMMA,
        "epsilons": EPSILONS, "deltas": DELTAS, "seeds": SEEDS, "rows": rows,
    }, indent=2))
    print(f"\nWrote {len(rows)} rows to {out_path}")
    write_manifest(OUT_DIR, experiment="e2_epsilon_sweep",
                    params={"epsilons": EPSILONS, "deltas": DELTAS, "fixed_ratio": FIXED_RATIO,
                            "k": K, "gamma": GAMMA, "seeds": SEEDS, "p_bar": p_bar, "zeta": zeta})


if __name__ == "__main__":
    main()
