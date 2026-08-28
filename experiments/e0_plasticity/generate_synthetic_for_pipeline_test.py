"""Populates a LocalSTFStore with SYNTHETIC records (is_synthetic=True) so
compute_plasticity_stats.py can be exercised end-to-end for $0 in this
sandbox, where network access to model-weight hosts (huggingface.co,
storage.googleapis.com) is blocked -- see docs/M0_STATUS.md for why no real
agent traces were collected in this session.

THIS IS A PIPELINE TEST, NOT AN M0 RESULT. Every record is stamped
is_synthetic=True and every downstream consumer defaults to excluding them.
Do not report numbers from this generator as a plasticity finding.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np

from mitosis.model.kernel import SyntheticKernel
from mitosis.sim.workload import sample_workflow
from mitosis.stf.local_store import LocalSTFStore
from mitosis.stf.schema import STFRecord

OUT_DB = Path(__file__).resolve().parent / "synthetic_pipeline_test.db"
N_RUNS = 300


def to_stf_records(run_id: str, pwg, fragments_by_parent) -> list[STFRecord]:
    records = []
    t = 0.0
    for node_id in pwg.g.nodes:
        lbl = pwg.label(node_id)
        parent = next(iter(pwg.g.predecessors(node_id)), None)
        dur = max(lbl.demand.total_wall_s_estimate, 0.05)
        records.append(STFRecord(
            run_id=run_id, node_id=node_id, parent_id=parent,
            role=lbl.role.value, model_class=lbl.model_class,
            prompt_sha=hashlib.sha256(f"{run_id}-{node_id}".encode()).hexdigest()[:16],
            ctx_embedding=lbl.context_embedding, tok_in=lbl.demand.tok_in,
            tok_out=lbl.demand.tok_out, tool_id=None, tool_latency_ms=lbl.demand.tool_wall_s * 1000,
            side_effect_class=lbl.side_effect.value, wall_start=t, wall_end=t + dur,
            node_energy_j=None, energy_source="unavailable", is_synthetic=True,
        ))
        t += dur
    return records


def main() -> None:
    kernel = SyntheticKernel(entropy_bits_target=1.6, max_children=4, max_depth=7, model_switch_prob=0.65)
    store = LocalSTFStore(OUT_DB)
    total_nodes = 0
    for seed in range(N_RUNS):
        w = sample_workflow(kernel, run_id=f"synthetic-{seed}", seed=seed + 10_000)
        store.write(to_stf_records(f"synthetic-{seed}", w.pwg, w.fragments_by_parent))
        total_nodes += w.pwg.n_nodes()
    store.close()
    print(f"Wrote {N_RUNS} SYNTHETIC runs ({total_nodes} nodes total) to {OUT_DB}")
    print("Reminder: this is a pipeline test corpus, not an M0 measurement.")


if __name__ == "__main__":
    main()
