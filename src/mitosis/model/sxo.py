"""Semantic Exactly-Once, SXO(sigma, eta) — Definition 5, Theorem 3.

With probability >= 1 - eta:
  (i)   every IRREVOCABLE side effect is applied exactly once (classical sense)
  (ii)  every consumer of v observes a value sigma-equivalent to v's committed value
  (iii) after any finite number of crashes, the delivered output is sigma-equivalent
        to the output of SOME crash-free execution

This module is the storage-agnostic ledger + checker. scl/ wires it to a real
backend (SQLite locally, Postgres-in-cluster in the deployed system) with the
SAME schema, so swapping backends never changes these invariants.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from mitosis.model.semantics import SemanticMetric, sigma_equivalent


class DuplicateEffectError(Exception):
    """Raised the instant a token is redeemed twice — this must NEVER happen,
    not even under injected crashes. Zero occurrences is the M4 gate.
    """


@dataclass
class EffectToken:
    token_id: str
    node_id: int
    redeemed: bool = False


@dataclass
class SXOLedger:
    """One ledger per workflow run. `metrics` maps role name -> SemanticMetric
    used to judge (ii)/(iii); `sigma` is the tolerance shared across roles
    unless a per-role override is supplied.
    """

    metrics: dict[str, SemanticMetric]
    sigma: float
    per_role_sigma: dict[str, float] = field(default_factory=dict)

    _tokens: dict[str, EffectToken] = field(default_factory=dict)
    _outputs: dict[int, list[object]] = field(default_factory=dict)  # node_id -> all produced outputs (incl. re-executions)
    _committed: dict[int, object] = field(default_factory=dict)      # node_id -> the ONE committed value
    _observations: list[tuple[int, object]] = field(default_factory=list)  # (node_id, value consumer saw)
    _role_of: dict[int, str] = field(default_factory=dict)
    duplicate_effects: int = 0

    def sigma_for(self, role: str) -> float:
        return self.per_role_sigma.get(role, self.sigma)

    def issue_token(self, node_id: int) -> EffectToken:
        tok = EffectToken(token_id=str(uuid.uuid4()), node_id=node_id)
        self._tokens[tok.token_id] = tok
        return tok

    def redeem(self, token: EffectToken) -> None:
        stored = self._tokens[token.token_id]
        if stored.redeemed:
            self.duplicate_effects += 1
            raise DuplicateEffectError(
                f"token {token.token_id} for node {stored.node_id} redeemed twice"
            )
        stored.redeemed = True

    def record_execution(self, node_id: int, role: str, output: object, *, commit: bool) -> None:
        """Record an execution's output. `commit` marks this as the value
        that becomes visible to consumers (only one execution per node
        should ever commit under correct SCL behaviour — see scl/commit.py).
        """
        self._role_of[node_id] = role
        self._outputs.setdefault(node_id, []).append(output)
        if commit:
            self._committed[node_id] = output

    def record_observation(self, node_id: int, observed_value: object) -> None:
        """A downstream consumer read v's output; record what it saw so we
        can check property (ii) against the committed value.
        """
        self._observations.append((node_id, observed_value))

    def check(self) -> "SXOReport":
        violations_ii: list[int] = []
        for node_id, observed in self._observations:
            role = self._role_of.get(node_id)
            metric = self.metrics.get(role) if role else None
            committed = self._committed.get(node_id)
            if metric is None or committed is None:
                continue
            if not sigma_equivalent(metric, committed, observed, self.sigma_for(role)):
                violations_ii.append(node_id)

        violations_iii: list[int] = []
        for node_id, outputs in self._outputs.items():
            role = self._role_of.get(node_id)
            metric = self.metrics.get(role) if role else None
            if metric is None or len(outputs) < 2:
                continue
            reference = outputs[0]  # first execution stands in for "some crash-free execution"
            for other in outputs[1:]:
                if not sigma_equivalent(metric, reference, other, self.sigma_for(role)):
                    violations_iii.append(node_id)
                    break

        return SXOReport(
            duplicate_effects=self.duplicate_effects,
            violations_consumer_view=tuple(sorted(set(violations_ii))),
            violations_replay_equivalence=tuple(sorted(set(violations_iii))),
            n_nodes_checked=len(self._outputs),
            n_observations=len(self._observations),
        )


@dataclass(frozen=True)
class SXOReport:
    duplicate_effects: int
    violations_consumer_view: tuple[int, ...]
    violations_replay_equivalence: tuple[int, ...]
    n_nodes_checked: int
    n_observations: int

    @property
    def holds(self) -> bool:
        """SXO(sigma, eta) holds for this run iff there are zero duplicated
        irrevocable effects (property (i) must be exact, not probabilistic)
        and the empirical violation counts are consistent with the target eta
        (checked at the experiment level across many runs, not per-run here).
        """
        return self.duplicate_effects == 0

    @property
    def sigma_violation_rate(self) -> float:
        total_checks = self.n_observations + self.n_nodes_checked
        if total_checks == 0:
            return 0.0
        n_violations = len(self.violations_consumer_view) + len(self.violations_replay_equivalence)
        return n_violations / total_checks
