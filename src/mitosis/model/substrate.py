"""Continuum substrate Q = (N, tier, A, Lambda, zeta, ell, B, P) — Definition 2.

zeta (setup cost) is the crux of the whole project: it must be MEASURED
(scripts/measure_zeta.py, serving/) and only ever used here as data, never
guessed. This module holds the substrate's *state* and a place to record
measured zeta; it does not itself measure anything.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from mitosis.model.types import Tier


@dataclass
class ContinuumNode:
    node_id: str
    tier: Tier
    capacity_slots: int  # A(n) — concurrent task slots
    resident_models: set[str] = field(default_factory=set)  # Lambda(n)
    used_slots: int = 0
    location: str = "us-central1"

    @property
    def free_slots(self) -> int:
        return max(self.capacity_slots - self.used_slots, 0)


@dataclass(frozen=True)
class LinkProfile:
    """ell (latency) and B (bandwidth) between two locations. Populate from
    configs/netem_profiles.yaml — these numbers are the emulation contract
    and MUST be disclosed as such in the paper (see docs/METHODOLOGY.md).
    """

    latency_ms: float
    bandwidth_mbps: float


class ContinuumSubstrate:
    """Registry of nodes + measured setup costs + link profiles + power model.

    zeta_table[(node_id, model_class)] -> seconds, populated empirically.
    A missing entry means "not yet measured" and callers must treat it as
    unknown (e.g. worst-case or explicitly excluded), never default to 0.
    """

    def __init__(self) -> None:
        self.nodes: dict[str, ContinuumNode] = {}
        self.zeta_table: dict[tuple[str, str], float] = {}
        self.links: dict[tuple[str, str], LinkProfile] = {}
        self.power_watts: dict[str, "PowerModel"] = {}

    def add_node(self, node: ContinuumNode) -> None:
        self.nodes[node.node_id] = node

    def set_zeta(self, node_id: str, model_class: str, seconds: float, *, source: str) -> None:
        """`source` must be 'measured' or 'estimated' (never silently omitted —
        see CLAUDE.md rule 8, applied here to setup cost as well as energy).
        """
        if source not in ("measured", "estimated"):
            raise ValueError("source must be 'measured' or 'estimated'")
        self.zeta_table[(node_id, model_class)] = seconds
        self._zeta_source = getattr(self, "_zeta_source", {})
        self._zeta_source[(node_id, model_class)] = source

    def zeta(self, node_id: str, model_class: str) -> float | None:
        """Returns None (not 0.0!) when unmeasured, so callers can't silently
        treat 'unknown' as 'free'.
        """
        return self.zeta_table.get((node_id, model_class))

    def is_resident(self, node_id: str, model_class: str) -> bool:
        return model_class in self.nodes[node_id].resident_models

    def make_resident(self, node_id: str, model_class: str) -> None:
        self.nodes[node_id].resident_models.add(model_class)

    def link(self, loc_a: str, loc_b: str) -> LinkProfile:
        if loc_a == loc_b:
            return LinkProfile(latency_ms=0.1, bandwidth_mbps=10_000.0)
        key = (loc_a, loc_b) if (loc_a, loc_b) in self.links else (loc_b, loc_a)
        if key not in self.links:
            raise KeyError(f"no link profile for {loc_a}<->{loc_b}; add to netem_profiles.yaml")
        return self.links[key]


@dataclass(frozen=True)
class PowerModel:
    """CPU energy is ESTIMATED via a TDP-scaled utilisation model, calibrated
    per machine type (configs/power_models.yaml). GPU energy, when the
    optional GPU tier is enabled, is MEASURED via NVML and bypasses this
    class entirely. Every downstream energy number must carry the tag from
    whichever path produced it — see stf/schema.py `energy_source`.
    """

    idle_watts: float
    tdp_watts: float
    source: str = "estimated"  # 'estimated' (TDP model) | 'measured' (NVML)

    def watts_at(self, utilisation: float) -> float:
        u = min(max(utilisation, 0.0), 1.0)
        return self.idle_watts + u * (self.tdp_watts - self.idle_watts)

    def joules(self, utilisation: float, duration_s: float) -> float:
        return self.watts_at(utilisation) * duration_s
