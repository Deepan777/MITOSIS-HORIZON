"""Core value types for the Plastic Workflow Graph model (Definition 1).

These are plain, immutable data carriers. Behaviour (expansion, scheduling,
verification) lives in the other model/ modules and in eo/, arb/, scl/.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Role(str, Enum):
    """r_v in Definition 1. Extend as new agent roles appear in real traces."""

    PLANNER = "planner"
    RETRIEVER = "retriever"
    CODER = "coder"
    VERIFIER = "verifier"
    TOOL_CALL = "tool_call"
    REDUCER = "reducer"
    ROOT = "root"


class SideEffectClass(str, Enum):
    """s_v in Definition 1. Determines the commit protocol in scl/."""

    PURE = "pure"
    RETRACTABLE = "retractable"
    IRREVOCABLE = "irrevocable"


class Tier(str, Enum):
    """Continuum tiers in the substrate Q (Definition 2)."""

    EDGE = "edge"
    REGIONAL = "regional"
    CLOUD = "cloud"
    CLOUD_GPU = "cloud_gpu"


@dataclass(frozen=True)
class ProcessingDemand:
    """p_v in Definition 1 — a *realisation* of the random variable, not its
    distribution. Distributions are handled by ExpansionKernel / EO.
    """

    tok_in: int = 0
    tok_out: int = 0
    tool_wall_s: float = 0.0

    @property
    def total_wall_s_estimate(self) -> float:
        """Cheap fallback estimate; real wall time is measured, not estimated,
        wherever we actually run something (see stf/ and scripts/measure_zeta.py).
        """
        # ~ tokens/sec varies hugely by model/tier; this is ONLY a placeholder
        # used before a real per-(tier, model) throughput table is available.
        tok_component = (self.tok_in + self.tok_out) / 20.0
        return tok_component + self.tool_wall_s


@dataclass(frozen=True)
class NodeLabel:
    """lambda(v) = (r_v, c_v, m_v, p_v, s_v) from Definition 1."""

    role: Role
    context_embedding: tuple[float, ...]  # c_v — placeholder-dim embedding
    model_class: str  # m_v — key into ContinuumSubstrate.resident models
    demand: ProcessingDemand  # p_v
    side_effect: SideEffectClass  # s_v
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Fragment:
    """F_v — a finite attributed DAG fragment emitted by the expansion kernel
    when node v completes. `internal_edges` are (local_idx, local_idx) pairs;
    nodes attach to the parent by convention (parent -> every fragment root).
    """

    node_labels: tuple[NodeLabel, ...]
    internal_edges: tuple[tuple[int, int], ...] = ()
    roots: tuple[int, ...] = (0,)  # indices into node_labels with no internal parent

    @property
    def n_children(self) -> int:
        return len(self.node_labels)

    @property
    def is_leaf(self) -> bool:
        return self.n_children == 0
