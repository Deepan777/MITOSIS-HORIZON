"""Plastic Workflow Graph (Definition 1).

G = {G_t}, G_t = (V_t, E_t, lambda_t), seeded by G_0 = ({v_root}, {}).
On completion of v with output o_v, an expansion kernel emits a child
fragment F_v ~ kappa(. | r_v, c_v, o_v, h_v); V and E grow accordingly.

THE DEFINING PROPERTY: the constraint set of the scheduling problem is a
random variable, measurable only after a parent completes. This module
only *represents* that growth; kernel.py supplies kappa.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import networkx as nx

from mitosis.model.types import Fragment, NodeLabel, Role, SideEffectClass, ProcessingDemand


class PlasticWorkflowGraph:
    """A single realised sample path of the PWG stochastic process.

    Backed by a networkx.DiGraph so downstream code (EO training, VDE
    consensus, drift accounting) can reuse standard graph algorithms.
    Node ids are monotonically increasing ints; node attribute 'label'
    holds a NodeLabel, 'status' holds one of {pending, running, done}.
    """

    _id_counter: itertools.count

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self.g = nx.DiGraph()
        self._id_counter = itertools.count()
        root_label = NodeLabel(
            role=Role.ROOT,
            context_embedding=(),
            model_class="none",
            demand=ProcessingDemand(),
            side_effect=SideEffectClass.PURE,
        )
        self.root = self._new_node(root_label, parent=None)

    def _new_node(self, label: NodeLabel, parent: int | None) -> int:
        node_id = next(self._id_counter)
        self.g.add_node(node_id, label=label, status="pending", output=None)
        if parent is not None:
            self.g.add_edge(parent, node_id)
        return node_id

    def label(self, node_id: int) -> NodeLabel:
        return self.g.nodes[node_id]["label"]

    def mark_running(self, node_id: int) -> None:
        self.g.nodes[node_id]["status"] = "running"

    def complete(self, node_id: int, output: object) -> None:
        self.g.nodes[node_id]["status"] = "done"
        self.g.nodes[node_id]["output"] = output

    def expand(self, parent_id: int, fragment: Fragment) -> list[int]:
        """Attach a freshly-revealed Fragment to `parent_id`. Returns the new
        node ids in fragment order. This is the ONLY way V_t/E_t grow —
        callers must go through the ExpansionKernel to obtain `fragment`,
        never fabricate one ad hoc, so that H(v) stays a meaningful quantity
        computed from the same kappa that generated the graph.
        """
        if self.g.nodes[parent_id]["status"] != "done":
            raise ValueError(
                f"node {parent_id} is not done; PWG only reveals structure "
                "after the parent completes (Definition 1)."
            )
        local_to_global: dict[int, int] = {}
        for local_idx, lbl in enumerate(fragment.node_labels):
            local_to_global[local_idx] = self._new_node(lbl, parent=None)
        for src, dst in fragment.internal_edges:
            self.g.add_edge(local_to_global[src], local_to_global[dst])
        for local_idx in fragment.roots:
            self.g.add_edge(parent_id, local_to_global[local_idx])
        return [local_to_global[i] for i in range(len(fragment.node_labels))]

    def ready_set(self) -> list[int]:
        """U(s) in the SPOS model: nodes whose parents are all done and which
        are themselves still pending.
        """
        ready = []
        for n, data in self.g.nodes(data=True):
            if data["status"] != "pending":
                continue
            preds = list(self.g.predecessors(n))
            if all(self.g.nodes[p]["status"] == "done" for p in preds):
                ready.append(n)
        return ready

    def depth(self, node_id: int) -> int:
        return nx.shortest_path_length(self.g, self.root, node_id)

    def subtree_nodes(self, node_id: int) -> set[int]:
        return nx.descendants(self.g, node_id) | {node_id}

    def n_nodes(self) -> int:
        return self.g.number_of_nodes()

    def is_dag(self) -> bool:
        return nx.is_directed_acyclic_graph(self.g)

    def child_multiset_roles(self, node_id: int) -> tuple[Role, ...]:
        """Used both by real-trace plasticity measurement (M0) and by the
        fragment-vocabulary miner (EO, M2): the observable shape of a
        completed expansion event.
        """
        children = sorted(self.g.successors(node_id))
        return tuple(self.label(c).role for c in children)
