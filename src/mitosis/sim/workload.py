"""Pre-sample a full PWG realisation for a given seed (bounded by kernel's
max_depth) so that: (a) a clairvoyant oracle can be given the true future
graph, (b) a synthetic conformal predictor can be scored against ground
truth with an exactly-controllable calibration error. The discrete-event
engine still only *reveals* nodes to online schedulers when their parent
completes -- pre-sampling is a reproducibility device, not a model of what
online schedulers see.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mitosis.model.kernel import ExpansionKernel
from mitosis.model.pwg import PlasticWorkflowGraph
from mitosis.model.types import Fragment, Role


@dataclass
class SampledWorkflow:
    pwg: PlasticWorkflowGraph
    fragments_by_parent: dict[int, Fragment]  # ground truth, for oracle + predictor scoring


def sample_workflow(kernel: ExpansionKernel, run_id: str, seed: int) -> SampledWorkflow:
    rng = np.random.default_rng(seed)
    pwg = PlasticWorkflowGraph(run_id)
    fragments_by_parent: dict[int, Fragment] = {}

    def expand_recursive(node_id: int, role: Role, depth: int) -> None:
        frag = kernel.sample_fragment(role, depth, rng)
        fragments_by_parent[node_id] = frag
        # Materialise into the pwg immediately (offline pre-sampling); the
        # online engine will still gate *visibility* by completion status.
        pwg.g.nodes[node_id]["status"] = "done"  # temporarily, to satisfy expand()'s guard
        new_ids = pwg.expand(node_id, frag) if frag.n_children > 0 else []
        pwg.g.nodes[node_id]["status"] = "pending"  # restore: engine drives real status
        for local_idx, child_id in enumerate(new_ids):
            child_role = frag.node_labels[local_idx].role
            expand_recursive(child_id, child_role, depth + 1)

    pwg.g.nodes[pwg.root]["status"] = "done"
    expand_recursive(pwg.root, Role.ROOT, depth=0)
    pwg.g.nodes[pwg.root]["status"] = "pending"
    return SampledWorkflow(pwg=pwg, fragments_by_parent=fragments_by_parent)
