"""Baseline schedulers for M6.

CLAUDE.md golden rule 10: "Baselines get equal engineering effort. No straw
men." That rule is easy to state and easy to violate by accident, so the
concrete commitments here are:

  * Every baseline uses the SAME placement helper as HORIZON's fallback lane,
    so no baseline is handicapped by worse node selection.
  * Every baseline gets the same residency_capacity. A baseline starved of
    cache slots would lose for a reason that has nothing to do with structure
    awareness.
  * One baseline (BeladyOptimalCache) is CLAIRVOYANT and is expected to be
    hard to beat. Including a baseline that MITOSIS may lose to is the point:
    if HORIZON beats LRU but not Belady, the honest conclusion is that the
    win comes from cache policy rather than from anticipation, and the paper
    must say so.

The taxonomy is deliberate. These differ along two independent axes:

  placement  : which node runs the work        (round-robin vs random)
  residency  : which model class gets evicted  (LRU / FIFO / LFU / Belady)

Separating them is what lets an ablation attribute a win to the right cause.
Theorem 1 is a statement about SETUP COST, i.e. the residency axis, so a
placement-only baseline (RandomPlacementLRU) is included specifically to show
that placement is NOT where the effect lives.
"""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field

from mitosis.model.substrate import ContinuumSubstrate
from mitosis.model.types import NodeLabel
from mitosis.sim.schedulers import PlacementDecision, _pick_least_loaded


def _load(node_id: str, label: NodeLabel, substrate: ContinuumSubstrate) -> float:
    """Pay the real, measured zeta for a cold load.

    Raises rather than defaulting when zeta is unknown: a baseline that
    silently treated an unmeasured zeta as 0 would look artificially strong,
    which is exactly the straw-man failure inverted.
    """
    z = substrate.zeta(node_id, label.model_class)
    if z is None:
        raise ValueError(f"zeta not measured for ({node_id}, {label.model_class})")
    substrate.make_resident(node_id, label.model_class)
    return z


@dataclass
class _CacheSchedulerBase:
    """Shared machinery. Subclasses differ ONLY in `_evict_choice`."""

    residency_capacity: int = 2
    _order: dict[str, list[str]] = field(default_factory=dict)   # node -> insertion/use order
    _freq: dict[str, Counter] = field(default_factory=dict)      # node -> use counts

    def _pick_node(self, substrate: ContinuumSubstrate) -> str:
        return _pick_least_loaded(substrate)

    def _evict_choice(self, node_id: str, resident: set[str]) -> str:
        raise NotImplementedError

    def _note_use(self, node_id: str, model_class: str) -> None:
        order = self._order.setdefault(node_id, [])
        if model_class in order:
            order.remove(model_class)
        order.append(model_class)
        self._freq.setdefault(node_id, Counter())[model_class] += 1

    def place(self, label: NodeLabel, substrate: ContinuumSubstrate,
              sim_time: float) -> PlacementDecision:
        node_id = self._pick_node(substrate)
        node = substrate.nodes[node_id]
        zeta_paid = 0.0
        if label.model_class not in node.resident_models:
            while len(node.resident_models) >= self.residency_capacity:
                victim = self._evict_choice(node_id, node.resident_models)
                node.resident_models.discard(victim)
                order = self._order.setdefault(node_id, [])
                if victim in order:
                    order.remove(victim)
            zeta_paid = _load(node_id, label, substrate)
        self._note_use(node_id, label.model_class)
        return PlacementDecision(node_id=node_id, zeta_paid=zeta_paid)


@dataclass
class LRUCacheScheduler(_CacheSchedulerBase):
    """Least-recently-used eviction. The standard cache policy and the closest
    analogue to what a naive model server does."""

    def _evict_choice(self, node_id: str, resident: set[str]) -> str:
        order = self._order.setdefault(node_id, [])
        for m in order:
            if m in resident:
                return m
        return sorted(resident)[0]


@dataclass
class FIFOCacheScheduler(_CacheSchedulerBase):
    """First-in-first-out eviction: ignores reuse entirely.

    Included because it is what you get from a queue-shaped cache with no
    recency tracking, which is common in simple serving stacks.
    """

    _arrival: dict[str, list[str]] = field(default_factory=dict)

    def _note_use(self, node_id: str, model_class: str) -> None:
        arr = self._arrival.setdefault(node_id, [])
        if model_class not in arr:
            arr.append(model_class)
        super()._note_use(node_id, model_class)

    def _evict_choice(self, node_id: str, resident: set[str]) -> str:
        for m in self._arrival.setdefault(node_id, []):
            if m in resident:
                return m
        return sorted(resident)[0]


@dataclass
class LFUCacheScheduler(_CacheSchedulerBase):
    """Least-frequently-used eviction. Genuinely competitive when a workload
    has a stable hot set, which agent workloads plausibly do (a planner model
    is used on every workflow)."""

    def _evict_choice(self, node_id: str, resident: set[str]) -> str:
        freq = self._freq.setdefault(node_id, Counter())
        # Ties broken by name for determinism, not by dict order.
        return min(sorted(resident), key=lambda m: freq.get(m, 0))


@dataclass
class RandomPlacementLRU(LRUCacheScheduler):
    """LRU residency, RANDOM node placement.

    Isolates the placement axis. Theorem 1 is about setup cost, so this
    baseline should perform close to LRUCacheScheduler -- and if it does not,
    that is evidence the experiment is measuring load balancing rather than
    the thing the theorem is about.
    """

    seed: int = 0
    _rng: random.Random | None = None

    def _pick_node(self, substrate: ContinuumSubstrate) -> str:
        if self._rng is None:
            self._rng = random.Random(self.seed)
        return self._rng.choice(sorted(substrate.nodes.keys()))


@dataclass
class BeladyOptimalCache(_CacheSchedulerBase):
    """CLAIRVOYANT optimal cache replacement (Belady's MIN): evict whichever
    resident model is next requested furthest in the future.

    This is provably the optimal eviction policy for a fixed request sequence,
    so it is a genuine UPPER BOUND on what any cache policy can achieve -- and
    therefore the hardest baseline in the set. It is not implementable in
    practice (it requires the future), and it must always be reported as an
    oracle bound, never as a competing practical system -- the same discipline
    CLAUDE.md already demands for PrewarmAllOracle.

    `future` is the remaining sequence of model classes, consumed as the
    simulation proceeds.
    """

    future: list[str] = field(default_factory=list)
    _cursor: int = 0

    def _next_use_index(self, model_class: str) -> int:
        for i in range(self._cursor, len(self.future)):
            if self.future[i] == model_class:
                return i
        return len(self.future) + 1  # never used again -> perfect eviction victim

    def _evict_choice(self, node_id: str, resident: set[str]) -> str:
        return max(sorted(resident), key=self._next_use_index)

    def place(self, label: NodeLabel, substrate: ContinuumSubstrate,
              sim_time: float) -> PlacementDecision:
        d = super().place(label, substrate, sim_time)
        self._cursor += 1
        return d


ALL_BASELINES = {
    "lru": LRUCacheScheduler,
    "fifo": FIFOCacheScheduler,
    "lfu": LFUCacheScheduler,
    "random_placement_lru": RandomPlacementLRU,
    "belady_oracle": BeladyOptimalCache,
}
