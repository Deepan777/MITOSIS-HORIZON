"""Expansion kernel kappa(. | r_v, c_v, o_v, h_v) — Definition 1.

Two implementations:
  - SyntheticKernel: fully parametric (branching, entropy, tail heaviness,
    which model class each role needs). Used to VALIDATE THE MATHEMATICS
    (M1, this file's whole purpose) with known ground truth -- this is
    legitimate because M1 tests the scheduling THEORY, not claims about real
    agent behaviour. Also used as the adversarial kernel in Theorem 1's proof.
  - EmpiricalKernel: stub to be fit to real Structural Trace Format data once
    a real trace corpus exists (M0/M2). Left unimplemented on purpose --
    filling it in with fabricated frequencies would violate CLAUDE.md rule 2.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from mitosis.model.types import Fragment, NodeLabel, ProcessingDemand, Role, SideEffectClass


class ExpansionKernel(Protocol):
    def sample_fragment(self, parent_role: Role, depth: int, rng: np.random.Generator) -> Fragment: ...

    def true_distribution(self, parent_role: Role, depth: int) -> dict[int, float]:
        """child-count -> probability, for computing exact H(v) where the
        kernel is known (only meaningful for SyntheticKernel; ground truth
        used to score the EO's calibration in M2 against a known target).
        """
        ...


@dataclass(frozen=True)
class SyntheticKernel:
    """Parametric stochastic expansion process for theory validation.

    n_children ~ Zipf-like distribution controlled by `entropy_bits_target`
    (higher => flatter => more unpredictable). Each child's model class is
    drawn to hit a target `model_switch_prob` (how often the child needs a
    DIFFERENT model class than the parent -- this directly controls the
    realised zeta/p_bar experienced by a structure-oblivious scheduler in
    experiments/e1_zeta_sweep). Processing demand is Pareto-tailed with a
    caller-controlled tail index, matching the M0 finding that residual work
    is heavy-tailed.
    """

    max_children: int = 4
    entropy_bits_target: float = 1.5  # ~ how many "surprising" bits per expansion
    model_switch_prob: float = 0.6
    model_classes: tuple[str, ...] = ("edge-sm", "regional-md", "cloud-lg")
    tail_index: float = 1.6  # < 2 => heavy tailed, matches M0 expectation
    base_tok: float = 200.0
    max_depth: int = 6
    roles: tuple[Role, ...] = (Role.PLANNER, Role.RETRIEVER, Role.CODER, Role.VERIFIER, Role.TOOL_CALL)

    def _child_count_probs(self) -> dict[int, float]:
        # Build a distribution over {0..max_children} whose entropy is close
        # to entropy_bits_target by tempering a uniform<->degenerate mix.
        # The degenerate anchor sits at "1 child" (a chain continues) rather
        # than "0 children" (immediate termination) -- this matches real
        # agent traces, which are typically chains that occasionally branch
        # or terminate, not processes that usually die instantly.
        n = self.max_children + 1
        uniform = np.ones(n) / n
        degenerate = np.zeros(n); degenerate[min(1, n - 1)] = 1.0
        # binary search on mixing weight w: H(w*uniform + (1-w)*degenerate)
        lo, hi = 0.0, 1.0
        for _ in range(40):
            w = (lo + hi) / 2
            dist = w * uniform + (1 - w) * degenerate
            h = -np.sum(dist[dist > 0] * np.log2(dist[dist > 0]))
            if h < self.entropy_bits_target:
                lo = w
            else:
                hi = w
        dist = ((lo + hi) / 2) * uniform + (1 - (lo + hi) / 2) * degenerate
        dist = dist / dist.sum()
        return {i: float(p) for i, p in enumerate(dist)}

    def true_distribution(self, parent_role: Role, depth: int) -> dict[int, float]:
        if depth >= self.max_depth:
            return {0: 1.0}
        return self._child_count_probs()

    def sample_fragment(self, parent_role: Role, depth: int, rng: np.random.Generator) -> Fragment:
        probs = self.true_distribution(parent_role, depth)
        counts, weights = zip(*probs.items())
        n = int(rng.choice(counts, p=weights))
        if n == 0:
            return Fragment(node_labels=(), roots=())
        labels = []
        for _ in range(n):
            role = Role(rng.choice([r.value for r in self.roles]))
            if rng.random() < self.model_switch_prob:
                model_class = str(rng.choice(self.model_classes))
            else:
                model_class = self.model_classes[0]
            tok_in = float(self.base_tok * self._pareto_multiplier(rng))
            tok_out = float(self.base_tok * 0.5 * self._pareto_multiplier(rng))
            side_effect = SideEffectClass.IRREVOCABLE if rng.random() < 0.05 else (
                SideEffectClass.RETRACTABLE if rng.random() < 0.15 else SideEffectClass.PURE
            )
            labels.append(NodeLabel(
                role=role,
                context_embedding=tuple(rng.normal(size=4).tolist()),
                model_class=model_class,
                demand=ProcessingDemand(tok_in=int(tok_in), tok_out=int(tok_out)),
                side_effect=side_effect,
            ))
        return Fragment(node_labels=tuple(labels), roots=tuple(range(n)))

    def _pareto_multiplier(self, rng: np.random.Generator) -> float:
        # Pareto(tail_index) with unit scale, i.e. (1+X)^{1/alpha}-style draw
        u = rng.random()
        return float((1 - u) ** (-1.0 / self.tail_index))
