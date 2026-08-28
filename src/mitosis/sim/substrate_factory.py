"""Helpers to build a ContinuumSubstrate for simulation experiments, with
zeta set directly from a controlled ratio (zeta/p_bar) rather than measured
on real hardware -- appropriate ONLY inside sim/, which validates the
scheduling theory. The real system (serving/, scripts/measure_zeta.py) must
never use this module.
"""
from __future__ import annotations

from mitosis.model.substrate import ContinuumNode, ContinuumSubstrate
from mitosis.model.types import Tier


def build_substrate(
    n_nodes: int,
    model_classes: list[str],
    zeta_seconds: float,
    capacity_slots: int = 2,
) -> ContinuumSubstrate:
    sub = ContinuumSubstrate()
    for i in range(n_nodes):
        node_id = f"node-{i}"
        sub.add_node(ContinuumNode(node_id, Tier.CLOUD, capacity_slots=capacity_slots))
        for m in model_classes:
            sub.set_zeta(node_id, m, zeta_seconds, source="estimated")  # theory-validation only
        # The synthetic PWG root carries model_class "none" (Definition 1
        # seed node performs no real inference) -- it is always "resident"
        # everywhere at zero cost, never a zeta event of interest.
        sub.set_zeta(node_id, "none", 0.0, source="estimated")
        sub.make_resident(node_id, "none")
    return sub
