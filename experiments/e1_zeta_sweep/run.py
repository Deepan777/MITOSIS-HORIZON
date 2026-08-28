"""E1 -- Theorem 1 validation: structure-oblivious competitive ratio grows as
Omega(min(k, zeta/p_bar)). Pure simulation, $0 GCP cost (M1 in the plan).

Sweeps zeta/p_bar in {0.1, 1, 5, 10, 25} x k (number of model classes) in
{2, 3, 5}, >= 15 seeds each. ALG = StructureObliviousLRU, OPT-proxy =
PrewarmAllOracle (a constructive upper bound on the true offline optimum --
see sim/schedulers.py docstring; NEVER call this "the" optimum in the paper).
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
from mitosis.sim.schedulers import PrewarmAllOracle, StructureObliviousLRU
from mitosis.sim.substrate_factory import build_substrate
from mitosis.sim.workload import sample_workflow

OUT_DIR = Path(__file__).resolve().parent
RATIOS = [0.1, 1.0, 5.0, 10.0, 25.0]
K_VALUES = [2, 3, 5]
SEEDS = list(range(15))  # >= 10 seeds per CLAUDE.md rule 7
N_SUBSTRATE_NODES = 3
RESIDENCY_CAPACITY = 2


def estimate_p_bar(kernel: SyntheticKernel, n_samples: int = 4000) -> float:
    """Empirical mean per-node service time under this kernel, used to derive
    zeta = ratio * p_bar for each sweep point. Measured from the SAME kernel
    used to generate the workflows, not assumed.
    """
    rng = np.random.default_rng(999)
    demands = []
    for _ in range(n_samples):
        frag = kernel.sample_fragment(Role.PLANNER, depth=1, rng=rng)
        for lbl in frag.node_labels:
            demands.append(lbl.demand.total_wall_s_estimate)
    return float(np.mean(demands)) if demands else 1.0


def main() -> None:
    kernel = SyntheticKernel(entropy_bits_target=1.6, max_children=4, max_depth=7, model_switch_prob=0.65)
    p_bar = estimate_p_bar(kernel)
    print(f"Estimated p_bar (mean per-node service time): {p_bar:.4f}s")

    rows = []
    for k in K_VALUES:
        model_classes = [f"model-{i}" for i in range(k)]
        for ratio in RATIOS:
            zeta = ratio * p_bar
            alg_ratios, hidden_fracs = [], []
            for seed in SEEDS:
                kernel_k = SyntheticKernel(
                    entropy_bits_target=1.6, max_children=4, max_depth=7,
                    model_switch_prob=0.65, model_classes=tuple(model_classes),
                )
                w = sample_workflow(kernel_k, run_id=f"k{k}_r{ratio}_s{seed}", seed=seed)
                if w.pwg.n_nodes() < 4:
                    continue  # degenerate tiny sample; skip rather than fabricate a ratio

                sub_alg = build_substrate(N_SUBSTRATE_NODES, model_classes, zeta, RESIDENCY_CAPACITY)
                res_alg = run_workflow(w, sub_alg, StructureObliviousLRU(RESIDENCY_CAPACITY), seed=seed)

                sub_opt = build_substrate(N_SUBSTRATE_NODES, model_classes, zeta, RESIDENCY_CAPACITY)
                res_opt = run_workflow(w, sub_opt, PrewarmAllOracle(), seed=seed)

                if res_opt.makespan <= 0:
                    continue
                ratio_val = res_alg.makespan / res_opt.makespan
                alg_ratios.append(ratio_val)
                rows.append({
                    "k": k, "target_ratio": ratio, "seed": seed,
                    "p_bar": p_bar, "zeta": zeta, "n_nodes": w.pwg.n_nodes(),
                    "alg_makespan": res_alg.makespan, "opt_makespan": res_opt.makespan,
                    "competitive_ratio": ratio_val,
                    "alg_zeta_paid": res_alg.total_zeta_paid,
                    "opt_zeta_paid": res_opt.total_zeta_paid,
                })
            if alg_ratios:
                print(f"k={k} zeta/p_bar={ratio:6.2f} zeta={zeta:7.3f}s "
                      f"-> median competitive ratio {np.median(alg_ratios):.3f} "
                      f"(n={len(alg_ratios)})")

    out_path = OUT_DIR / "raw_results.json"
    out_path.write_text(json.dumps({
        "p_bar": p_bar, "ratios": RATIOS, "k_values": K_VALUES,
        "seeds": SEEDS, "residency_capacity": RESIDENCY_CAPACITY,
        "n_substrate_nodes": N_SUBSTRATE_NODES, "rows": rows,
    }, indent=2))
    print(f"\nWrote {len(rows)} rows to {out_path}")
    write_manifest(OUT_DIR, experiment="e1_zeta_sweep",
                    params={"ratios": RATIOS, "k_values": K_VALUES, "seeds": SEEDS,
                            "n_substrate_nodes": N_SUBSTRATE_NODES, "residency_capacity": RESIDENCY_CAPACITY,
                            "p_bar": p_bar})


if __name__ == "__main__":
    main()
