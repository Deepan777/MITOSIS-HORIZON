"""Volatile Data Envelope: cross-tier replica placement (M5).

Decides which tiers hold replicas of a committed envelope so that readers on
any tier can fetch it within a latency budget, subject to a replica count
budget.

THE HONEST CAVEAT, FIRST. Every inter-tier latency this module reasons about
is EMULATED (configs/netem_profiles.yaml, applied with `tc netem`), because
CLAUDE.md golden rule 1 pins the project to a single zone where real
node-to-node latency is ~0.1ms. A genuine continuum differs by three orders
of magnitude. THREATS_TO_VALIDITY #6 commits to disclosing this rather than
implying a real multi-region deployment, and docs/METHODOLOGY.md states it
for the paper. Nothing here is a measurement.

WHY A BUDGET AT ALL. Replicating to every tier trivially minimises read
latency and is what a system with no cost model would do. The budget is what
makes placement a decision: each extra replica costs storage and, more
importantly, cross-tier egress on every write. The policy below is therefore
scored on read latency ACHIEVED PER REPLICA SPENT, not on latency alone.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class LinkTable:
    """Symmetric tier-to-tier latency, loaded from the emulation contract."""

    latency_ms: dict[tuple[str, str], float]
    intra_tier_ms: float

    def between(self, a: str, b: str) -> float:
        if a == b:
            return self.intra_tier_ms
        key = (a, b) if (a, b) in self.latency_ms else (b, a)
        if key not in self.latency_ms:
            raise KeyError(
                f"no emulated link profile for {a}<->{b}; add it to "
                "configs/netem_profiles.yaml rather than assuming a value"
            )
        return self.latency_ms[key]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "LinkTable":
        raw = yaml.safe_load(Path(path).read_text())
        if raw.get("source") != "emulated":
            # A profile file claiming to be measured would change what every
            # downstream number means, so refuse rather than silently accept.
            raise ValueError("netem profile must declare source: emulated")
        table = {(l["a"], l["b"]): float(l["latency_ms"]) for l in raw["links"]}
        return cls(latency_ms=table, intra_tier_ms=float(raw["intra_tier"]["latency_ms"]))


@dataclass
class ReplicaPlacement:
    tiers: tuple[str, ...]
    read_weights: dict[str, float]      # expected read share per tier
    links: LinkTable
    budget: int = 2

    def _worst_read_ms(self, replicas: tuple[str, ...]) -> float:
        """Worst-case read latency over all reader tiers.

        Worst case rather than mean, deliberately: a placement that serves 95%
        of reads instantly and strands one tier at 65ms has a flattering mean
        and a bad tail, and tail latency is what a user actually experiences.
        The mean is reported alongside, never instead.
        """
        return max(min(self.links.between(r, rep) for rep in replicas) for r in self.tiers)

    def _mean_read_ms(self, replicas: tuple[str, ...]) -> float:
        total_w = sum(self.read_weights.get(t, 0.0) for t in self.tiers) or 1.0
        return sum(
            self.read_weights.get(t, 0.0) * min(self.links.between(t, rep) for rep in replicas)
            for t in self.tiers
        ) / total_w

    def choose(self, objective: str = "worst") -> dict:
        """Exhaustive search over tier subsets within the budget.

        Exhaustive is honest here rather than lazy: the continuum has 3-4
        tiers, so the search space is at most a few dozen subsets. A greedy
        heuristic would introduce approximation error into a result that does
        not need it, and would then have to be defended.
        """
        from itertools import combinations

        if self.budget < 1:
            raise ValueError("budget must be >= 1; zero replicas means no data")

        best, best_score = None, float("inf")
        evaluated = []
        for size in range(1, min(self.budget, len(self.tiers)) + 1):
            for combo in combinations(self.tiers, size):
                worst = self._worst_read_ms(combo)
                mean = self._mean_read_ms(combo)
                score = worst if objective == "worst" else mean
                evaluated.append({"replicas": list(combo), "worst_read_ms": round(worst, 3),
                                  "mean_read_ms": round(mean, 3), "n_replicas": size})
                # Tie-break toward FEWER replicas: equal latency for less cost
                # is strictly better, and without this the search would happily
                # spend its whole budget for no gain.
                if score < best_score - 1e-9 or (
                        abs(score - best_score) <= 1e-9 and best is not None
                        and size < len(best)):
                    best, best_score = combo, score

        return {
            "objective": objective,
            "budget": self.budget,
            "chosen": list(best),
            "worst_read_ms": round(self._worst_read_ms(best), 3),
            "mean_read_ms": round(self._mean_read_ms(best), 3),
            "latency_source": "emulated (configs/netem_profiles.yaml)",
            "all_candidates": sorted(evaluated, key=lambda e: (e["worst_read_ms"], e["n_replicas"])),
        }
