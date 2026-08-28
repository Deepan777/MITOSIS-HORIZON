"""sigma-equivalence, sigma-idempotence, Lipschitz drift accounting
(Definition 4, Lemma 3.1, Theorem 3.2).

sigma-equivalence is a metric ball and metric balls do NOT compose: a parent
drifting by sigma can push a child's input outside the region where the
child's own sigma-guarantee holds. This module implements the composition
law and the contractivity test that decides where barriers are required.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol


class SemanticMetric(Protocol):
    """d_tau: X x X -> [0, inf). One instance per task type (role)."""

    def distance(self, a: object, b: object) -> float: ...


@dataclass(frozen=True)
class ExactMatchMetric:
    def distance(self, a: object, b: object) -> float:
        return 0.0 if a == b else float("inf")


@dataclass(frozen=True)
class EmbeddingCosineMetric:
    """distance = 1 - cosine_similarity, using a caller-supplied embedder.
    The embedder is injected so tests never depend on a real model.
    """

    embed: Callable[[object], tuple[float, ...]]

    def distance(self, a: object, b: object) -> float:
        import numpy as np

        va, vb = np.array(self.embed(a)), np.array(self.embed(b))
        na, nb = np.linalg.norm(va), np.linalg.norm(vb)
        if na == 0 or nb == 0:
            return 1.0
        cos = float(np.dot(va, vb) / (na * nb))
        return 1.0 - cos


def sigma_equivalent(metric: SemanticMetric, a: object, b: object, sigma: float) -> bool:
    """o == o' iff d_tau(o, o') <= sigma. Definition 4."""
    return metric.distance(a, b) <= sigma


@dataclass
class VerifierStats:
    """Empirically measured false-accept rate alpha for an LLM-judge-style
    verifier. NEVER assumed — see CLAUDE.md rule 2. Callers must call
    `record` on a labelled calibration set before trusting `alpha`.
    """

    n_labelled: int = 0
    n_false_accept: int = 0

    def record(self, judge_said_equivalent: bool, ground_truth_equivalent: bool) -> None:
        if judge_said_equivalent:
            self.n_labelled += 1
            if not ground_truth_equivalent:
                self.n_false_accept += 1

    @property
    def alpha(self) -> float:
        if self.n_labelled == 0:
            raise ValueError(
                "alpha requested before any calibration data recorded; "
                "SXO claims must be conditional on a measured alpha, not a default."
            )
        return self.n_false_accept / self.n_labelled


@dataclass
class LipschitzEstimator:
    """L_hat_tau per role, fit by perturbing inputs within radius sigma and
    measuring output displacement (Lemma 3.1). Maintains a running per-path
    product so ARB/SCL know when the contractivity condition
    (Theorem 3.2: product_j L_tau_j < 1) is violated and a canonicalisation
    barrier must be inserted.
    """

    estimates: dict[str, list[float]] = field(default_factory=dict)

    def observe(self, role: str, input_perturbation: float, output_displacement: float) -> None:
        if input_perturbation <= 0:
            return
        ratio = output_displacement / input_perturbation
        self.estimates.setdefault(role, []).append(ratio)

    def l_hat(self, role: str) -> float:
        """Returns the estimated Lipschitz constant, or +inf if unmeasured
        (fail safe: treat unmeasured roles as non-contractive so a barrier
        is inserted rather than silently assuming safety).
        """
        obs = self.estimates.get(role)
        if not obs:
            return float("inf")
        # Use the observed max, not the mean: Lipschitz constants are a
        # worst-case notion (Lemma 3.1's composition bound needs sup, not avg).
        return max(obs)

    def path_product(self, roles: list[str]) -> float:
        product = 1.0
        for r in roles:
            product *= self.l_hat(r)
        return product

    def needs_barrier(self, roles: list[str]) -> bool:
        """Theorem 3.2: a barrier is required as soon as the running product
        first exceeds 1 along the path.
        """
        return self.path_product(roles) > 1.0

    def barrier_insertion_points(self, roles: list[str]) -> list[int]:
        """Greedy prefix scan: insert a barrier (product reset to 1, cost
        accounted for by the caller) at every prefix index where the running
        product FIRST exceeds 1. Theorem 3.2 claims O(log D) barriers suffice
        under geometric growth; this is the mechanism, not the proof —
        the proof is checked empirically in experiments/e5_drift_barriers.
        """
        points: list[int] = []
        running = 1.0
        for i, r in enumerate(roles):
            running *= self.l_hat(r)
            if running > 1.0:
                points.append(i)
                running = 1.0  # canonicaliser has L = 0 on the semantic component
        return points
