"""Three scheduler policies for experiments/e1_zeta_sweep and e2_epsilon_sweep.

  StructureObliviousLRU : learns a node's requirements only when it becomes
                           ready (parent done). LRU model residency. This is
                           "ALG" in Theorem 1.
  PrewarmAllOracle       : pre-loads every model class the workflow will EVER
                           need onto every node once, before processing
                           starts, then runs structure-obliviously. This is a
                           constructive, honestly-labelled OPT PROXY matching
                           the proof sketch's OPT = O(k*zeta + D*p_bar) upper
                           bound -- NOT the true offline optimum, which is
                           NP-hard in general. Always report it as "OPT proxy".
  HorizonScheduler       : implements HORIZON(gamma) (Algorithm A2) against a
                           SYNTHETIC conformal predictor with an EXACTLY
                           controllable miscoverage delta and calibration
                           error epsilon (see sim/predictor.py), so
                           experiments/e2_epsilon_sweep can sweep epsilon
                           directly rather than depending on a trained model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from mitosis.model.substrate import ContinuumSubstrate
from mitosis.model.types import NodeLabel


@dataclass
class PlacementDecision:
    node_id: str
    zeta_paid: float  # seconds actually paid for a cold model load, 0.0 if resident


class Scheduler(Protocol):
    def place(self, label: NodeLabel, substrate: ContinuumSubstrate, sim_time: float) -> PlacementDecision: ...


class _RoundRobin:
    """Deterministic, reproducible load spreading across substrate nodes.

    NOTE: ContinuumNode.used_slots is intentionally NOT used as a live load
    signal here -- SimPy's own Resource objects (held by the engine, not the
    substrate) are the actual source of truth for in-flight occupancy, and
    threading that through every Scheduler.place() call would complicate the
    Scheduler protocol for a small gain in this synthetic-workload sweep.
    Round-robin keeps assignment spread across all nodes (avoiding the
    single-node degeneracy a naive "least loaded on a field nobody updates"
    policy would silently fall into) while staying fully deterministic and
    seed-independent, which is what a reproducible theory-validation
    experiment needs.
    """

    _counters: dict[int, int] = {}

    @classmethod
    def pick(cls, substrate: ContinuumSubstrate) -> str:
        key = id(substrate)
        node_ids = sorted(substrate.nodes.keys())
        i = cls._counters.get(key, 0)
        cls._counters[key] = i + 1
        return node_ids[i % len(node_ids)]


def _pick_least_loaded(substrate: ContinuumSubstrate) -> str:
    return _RoundRobin.pick(substrate)


@dataclass
class StructureObliviousLRU:
    residency_capacity: int = 2  # max resident model classes per node (forces eviction)
    _lru: dict[str, list[str]] = field(default_factory=dict)  # node_id -> [model_class, ...] most-recent-last

    def note_external_residency(self, node_id: str, model_class: str, substrate: ContinuumSubstrate) -> None:
        """Sync point for residency changes made OUTSIDE this scheduler's own
        place() (e.g. HorizonScheduler promoting a hit onto a node this
        fallback lane also serves). Without this, node.resident_models and
        this scheduler's own `_lru` bookkeeping silently diverge, and a later
        eviction can try to pop from an LRU list that never heard about the
        externally-added entry -- that mismatch WAS a real crash
        (IndexError: pop from empty list), not a hypothetical one.
        """
        lru = self._lru.setdefault(node_id, [])
        if model_class in lru:
            lru.remove(model_class)
        lru.append(model_class)
        node = substrate.nodes[node_id]
        while len(lru) > self.residency_capacity:
            evict = lru.pop(0)
            node.resident_models.discard(evict)

    def place(self, label: NodeLabel, substrate: ContinuumSubstrate, sim_time: float) -> PlacementDecision:
        node_id = _pick_least_loaded(substrate)
        node = substrate.nodes[node_id]
        lru = self._lru.setdefault(node_id, [])
        zeta_paid = 0.0
        if label.model_class in node.resident_models:
            # Residency can be set outside this scheduler's own LRU bookkeeping
            # (e.g. the synthetic PWG root's "none" model, pre-seeded by
            # substrate_factory) -- self-heal rather than crash on that.
            if label.model_class in lru:
                lru.remove(label.model_class)
            lru.append(label.model_class)
        else:
            # Defensive: node.resident_models may exceed residency_capacity if
            # another scheduler (HORIZON's hit path) added entries directly;
            # evict down to capacity-1 using whatever LRU knowledge exists,
            # falling back to an arbitrary (but deterministic) member rather
            # than crashing if LRU bookkeeping is incomplete for this node.
            while len(node.resident_models) >= self.residency_capacity:
                if lru:
                    evict = lru.pop(0)
                else:
                    evict = sorted(node.resident_models)[0]
                node.resident_models.discard(evict)
            z = substrate.zeta(node_id, label.model_class)
            if z is None:
                raise ValueError(f"zeta not measured/configured for ({node_id}, {label.model_class})")
            zeta_paid = z
            substrate.make_resident(node_id, label.model_class)
            lru.append(label.model_class)
        return PlacementDecision(node_id=node_id, zeta_paid=zeta_paid)


@dataclass
class PrewarmAllOracle:
    """OPT PROXY. Call `prewarm(substrate, all_model_classes)` once before the
    simulation starts (this is what "knowing the whole expansion sequence"
    buys an offline scheduler); thereafter behaves like StructureObliviousLRU
    but with unlimited residency capacity so it never evicts and never pays
    zeta again mid-run.
    """

    residency_capacity: int = 10_000
    _lru: dict[str, list[str]] = field(default_factory=dict)
    _prewarmed: bool = False

    def prewarm(self, substrate: ContinuumSubstrate, model_classes: list[str]) -> float:
        total = 0.0
        for node_id in substrate.nodes:
            for m in model_classes:
                if m not in substrate.nodes[node_id].resident_models:
                    z = substrate.zeta(node_id, m)
                    if z is None:
                        continue
                    total += z
                    substrate.make_resident(node_id, m)
        self._prewarmed = True
        return total

    def place(self, label: NodeLabel, substrate: ContinuumSubstrate, sim_time: float) -> PlacementDecision:
        if not self._prewarmed:
            raise RuntimeError("PrewarmAllOracle.prewarm() must be called before simulation starts")
        node_id = _pick_least_loaded(substrate)
        return PlacementDecision(node_id=node_id, zeta_paid=0.0)  # never pays zeta again by construction


@dataclass
class Reservation:
    node_id: str
    model_class: str
    zeta_started_at: float
    zeta_duration: float
    weight: float

    def ready_at(self) -> float:
        return self.zeta_started_at + self.zeta_duration


@dataclass
class HorizonScheduler:
    """Algorithm A2, HORIZON(gamma). Reservations are made when a parent
    STARTS (see engine.py: on_parent_start), not when it finishes -- that is
    the entire mechanism by which anticipation hides zeta behind the
    parent's own remaining service time. Falls back to StructureObliviousLRU
    for anything not covered by a live reservation (mandatory fallback lane,
    robustness arm of Theorem 2).
    """

    gamma: float
    residency_capacity: int = 2
    total_slots_hint: int = 1  # set by engine at construction time to the true total
    fallback: "StructureObliviousLRU" = field(default_factory=StructureObliviousLRU)
    _reservations: dict[tuple[int, int], Reservation] = field(default_factory=dict)  # (parent_id, child_local_idx) -> Reservation
    _reserved_slots: int = 0

    def capacity_available_for_reservation(self) -> bool:
        return self._reserved_slots < self.gamma * max(self.total_slots_hint, 1)

    def begin_reservation(
        self, parent_id: int, child_local_idx: int, model_class: str,
        substrate: ContinuumSubstrate, sim_time: float,
    ) -> Reservation | None:
        if not self.capacity_available_for_reservation():
            return None  # robustness cap hit; this predicted child served by fallback lane
        node_id = _pick_least_loaded(substrate)
        node = substrate.nodes[node_id]
        if model_class in node.resident_models:
            zeta = 0.0
        else:
            zeta = substrate.zeta(node_id, model_class)
            if zeta is None:
                return None
        res = Reservation(node_id=node_id, model_class=model_class,
                           zeta_started_at=sim_time, zeta_duration=zeta, weight=1.0)
        self._reservations[(parent_id, child_local_idx)] = res
        self._reserved_slots += 1
        return res

    def promote_or_fallback(
        self, parent_id: int, child_local_idx: int, label: NodeLabel,
        substrate: ContinuumSubstrate, sim_time: float,
    ) -> tuple[PlacementDecision, bool]:
        """Returns (decision, hit). hit=True means a live reservation for
        this exact (parent, child_local_idx, model_class) existed and is
        promoted -- Theorem 2's 'covered round' with correct attributes.
        """
        res = self._reservations.pop((parent_id, child_local_idx), None)
        if res is not None:
            self._reserved_slots = max(self._reserved_slots - 1, 0)
            if res.model_class == label.model_class:
                substrate.make_resident(res.node_id, label.model_class)
                # Route through the fallback lane's OWN LRU bookkeeping so it
                # never diverges from substrate.resident_models -- see
                # note_external_residency's docstring for the crash this fixes.
                self.fallback.note_external_residency(res.node_id, label.model_class, substrate)
                # zeta already amortised against the parent's own runtime by
                # the engine; no additional zeta on this node's critical path.
                return PlacementDecision(node_id=res.node_id, zeta_paid=0.0), True
        # Miss: either no reservation existed (miscoverage) or the model
        # class was corrupted (calibration error) -- structure-oblivious
        # fallback pays real zeta, on the critical path, same as ALG.
        decision = self.fallback.place(label, substrate, sim_time)
        return decision, False

    def place(self, label: NodeLabel, substrate: ContinuumSubstrate, sim_time: float) -> PlacementDecision:
        """Delegate for nodes with no parent (the PWG root): there is no
        prior 'parent start' event to have anticipated them from, so they
        are necessarily served by the structure-oblivious fallback lane.
        """
        return self.fallback.place(label, substrate, sim_time)
