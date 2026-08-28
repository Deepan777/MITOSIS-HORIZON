"""Prewarm controller (M3) -- turns ArbDecision values into real Pods.

WHAT THIS CLOSES. `arb/broker.py` decides which model class to pre-warm on
which node; until now nothing carried a decision out, and the broker's own
docstring said so. This is that missing half: a reconciler that takes the
decision stream and drives a cluster toward it.

THE SCOPE CLAIM, STATED PRECISELY, because the paper must not overclaim.
This is NOT a kube-scheduler plugin intercepting binding decisions. It is an
out-of-band controller that creates and deletes prewarm Pods pinned to named
nodes. It therefore demonstrates the MECHANISM (speculative residency
established before the request arrives, capped by gamma) without claiming the
integration depth a scheduler plugin would have. docs/METHODOLOGY.md sec 4.

WHY A BACKEND PROTOCOL. Reconciliation logic and Kubernetes I/O are separated
so the loop can be tested exhaustively at $0 against a fake, and so a failure
in a live run is attributable to one side or the other. A controller whose
logic can only be exercised by spending money on a cluster is a controller
that will be under-tested.

THE INVARIANT THE RECONCILER MAINTAINS: the set of live prewarm Pods equals
the set of live reservations. Nothing else. Every action is derived from a
diff against that invariant, so a crashed controller re-converges on restart
instead of double-creating -- the same idempotency argument SXO makes for
effects, applied to Pods.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol

from mitosis.arb.broker import ArbDecision


class PrewarmBackend(Protocol):
    """The cluster operations the controller needs, and nothing more."""

    def create(self, name: str, model_class: str, node: str) -> None: ...
    def delete(self, name: str) -> None: ...
    def is_ready(self, name: str) -> bool: ...
    def list_prewarm(self) -> list[str]: ...


def pod_name(key: tuple[int, int]) -> str:
    """Deterministic name from the reservation key.

    Determinism is what makes the reconciler idempotent: a re-issued decision
    maps to the SAME Pod name, so the create is refused by the API server as
    AlreadyExists rather than producing a duplicate. This is the Pod-level
    analogue of the semantic key in scl/.
    """
    parent, child = key
    return f"mitosis-prewarm-{parent}-{child}"


@dataclass
class PrewarmRecord:
    name: str
    key: tuple[int, int]
    model_class: str
    node: str
    created_at: float
    ready_at: float | None = None

    @property
    def warmup_s(self) -> float | None:
        """Wall-clock zeta actually paid on real infrastructure, or None.

        None -- never 0.0 -- while the Pod has not reported Ready. Golden
        rule 6: an unobserved warm-up is missing data, not a fast one.
        """
        return None if self.ready_at is None else self.ready_at - self.created_at


@dataclass
class PrewarmController:
    """Reconciles broker decisions onto a cluster.

    Holds no scheduling policy of its own. Every decision about WHAT to warm
    comes from the broker; this object only decides HOW to make the cluster
    match, and records what that cost in wall-clock time.
    """

    backend: PrewarmBackend
    records: dict[tuple[int, int], PrewarmRecord] = field(default_factory=dict)
    n_created: int = 0
    n_deleted: int = 0
    n_create_skipped: int = 0
    n_backend_errors: int = 0

    def apply(self, decision: ArbDecision, now: float | None = None) -> str:
        """Carry out one decision. Returns the action actually taken.

        Backend errors are counted and returned as an outcome rather than
        raised. A controller that dies on one failed API call cannot maintain
        an invariant across a preemption, and preemption is the normal case on
        Spot nodes -- the substrate this project is pinned to.
        """
        now = time.monotonic() if now is None else now

        if decision.action == "noop":
            return "noop"

        if decision.action == "prewarm":
            key, name = decision.key, pod_name(decision.key)
            if key in self.records:
                self.n_create_skipped += 1
                return "already-exists"
            try:
                self.backend.create(name, decision.model_class, decision.target_node)
            except Exception:
                self.n_backend_errors += 1
                return "error"
            self.records[key] = PrewarmRecord(
                name=name, key=key, model_class=decision.model_class,
                node=decision.target_node, created_at=now)
            self.n_created += 1
            return "created"

        if decision.action == "release":
            key = decision.key
            rec = self.records.pop(key, None)
            if rec is None:
                return "unknown"
            try:
                self.backend.delete(rec.name)
            except Exception:
                self.n_backend_errors += 1
                return "error"
            self.n_deleted += 1
            return "deleted"

        return "unhandled"

    def poll_ready(self, now: float | None = None) -> list[tuple[int, int]]:
        """Stamp ready_at on any reservation whose Pod has become Ready.

        Returns the keys that transitioned on THIS poll, so a caller can feed
        broker.mark_ready() without re-notifying. The transition is recorded
        once and never revised: warm-up time is measured, not re-derived.
        """
        now = time.monotonic() if now is None else now
        transitioned = []
        for key, rec in self.records.items():
            if rec.ready_at is not None:
                continue
            try:
                if self.backend.is_ready(rec.name):
                    rec.ready_at = now
                    transitioned.append(key)
            except Exception:
                self.n_backend_errors += 1
        return transitioned

    def reconcile(self) -> dict:
        """Force the cluster to match this controller's records.

        Deletes prewarm Pods with no corresponding reservation (orphans left
        by a crashed controller) and reports records whose Pod has vanished
        (evicted -- the Spot case). Reporting rather than silently recreating:
        an evicted prewarm is a real event the experiment must see, not
        something a reconciler should paper over.
        """
        try:
            live = set(self.backend.list_prewarm())
        except Exception:
            self.n_backend_errors += 1
            return {"error": True, "orphans_deleted": 0, "vanished": []}

        wanted = {r.name for r in self.records.values()}
        orphans = live - wanted
        for name in sorted(orphans):
            try:
                self.backend.delete(name)
                self.n_deleted += 1
            except Exception:
                self.n_backend_errors += 1
        vanished = sorted(name for name in wanted - live)
        return {"error": False, "orphans_deleted": len(orphans), "vanished": vanished}

    def stats(self) -> dict:
        warm = [r.warmup_s for r in self.records.values() if r.warmup_s is not None]
        return {
            "n_created": self.n_created,
            "n_deleted": self.n_deleted,
            "n_create_skipped": self.n_create_skipped,
            "n_backend_errors": self.n_backend_errors,
            "n_records": len(self.records),
            "n_ready": len(warm),
            # None when nothing reached Ready -- see PrewarmRecord.warmup_s.
            "mean_warmup_s": (sum(warm) / len(warm)) if warm else None,
        }
