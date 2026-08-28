"""Anticipatory Reservation Broker (M3).

The scheduling logic HORIZON(gamma) needs, factored out of the simulator so
the SAME decisions can drive a real cluster. `sim/schedulers.py`'s
HorizonScheduler is the in-simulation version; this is the component a
controller calls against live infrastructure.

SCOPE, STATED PLAINLY. The ambitious form of M3 is a kube-scheduler plugin
that intercepts binding decisions. This is the pragmatic form: a broker that
decides WHICH model class to pre-warm on WHICH node and WHEN. It emits
ArbDecision values rather than acting on a cluster itself.

WHAT IS NOT BUILT: the controller that would realise those decisions as real
prewarm Pods against a live cluster. The decision logic here is complete and
tested; turning a decision into a Pod is not. docs/METHODOLOGY.md sec 4 states
this, and the paper must say which one was built rather than implying the
scheduler-plugin form.

THE TWO THINGS THAT MAKE THIS MORE THAN A CACHE:

1. Reservations are opened when a parent STARTS, not when it finishes. That
   is the entire source of the advantage: the load overlaps work that is
   already running. A cache, however good, can only react after the request
   arrives -- which is why Belady's optimal eviction still loses to this in
   experiments/e6_ablations.

2. The gamma cap bounds how much capacity may be held speculatively. Without
   it a confidently-wrong oracle could reserve the whole cluster for children
   that never materialise, which is precisely the failure Theorem 2's
   robustness arm exists to rule out. The cap is what makes a bad predictor
   merely unhelpful rather than harmful.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum


class ReservationState(str, Enum):
    PENDING = "pending"      # capacity held, warm-up not confirmed
    READY = "ready"          # model resident, ready to accept the child
    PROMOTED = "promoted"    # a real child claimed it -- a prediction that paid off
    RELEASED = "released"    # expired or cancelled -- a prediction that did not


@dataclass
class Reservation:
    key: tuple[int, int]          # (parent_node_id, child_index)
    model_class: str
    target_node: str
    opened_at: float
    ttl_s: float
    state: ReservationState = ReservationState.PENDING

    def is_expired(self, now: float) -> bool:
        return (now - self.opened_at) > self.ttl_s


@dataclass
class ArbDecision:
    """What the controller should actually do. Separated from the broker's
    bookkeeping so the decision can be logged, replayed and tested without a
    cluster attached."""

    action: str                   # "prewarm" | "release" | "noop"
    model_class: str | None = None
    target_node: str | None = None
    key: tuple[int, int] | None = None
    reason: str = ""


@dataclass
class AnticipatoryReservationBroker:
    """Admission control for speculative pre-warming.

    `gamma` is the fraction of total slots that may be held speculatively at
    once. `capacity_slots` is the cluster's total.
    """

    gamma: float
    capacity_slots: int
    ttl_s: float = 300.0
    _reservations: dict[tuple[int, int], Reservation] = field(default_factory=dict)
    # Counters exist so an experiment can report WHY the broker behaved as it
    # did -- a promotion rate is the observable that says whether the oracle
    # was actually useful, and it is not recoverable from makespan alone.
    n_opened: int = 0
    n_promoted: int = 0
    n_released_expired: int = 0
    n_refused_capacity: int = 0

    # -- capacity -----------------------------------------------------------

    @property
    def held_slots(self) -> int:
        return sum(1 for r in self._reservations.values()
                   if r.state in (ReservationState.PENDING, ReservationState.READY))

    @property
    def budget(self) -> int:
        return max(0, int(self.gamma * self.capacity_slots))

    def has_capacity(self) -> bool:
        return self.held_slots < self.budget

    # -- lifecycle ----------------------------------------------------------

    def open(self, key: tuple[int, int], model_class: str, target_node: str,
             now: float | None = None) -> ArbDecision:
        now = time.monotonic() if now is None else now
        self.expire(now)

        if key in self._reservations:
            return ArbDecision("noop", reason="already reserved", key=key)
        if not self.has_capacity():
            # Refusal is NOT a failure. The predicted child is simply served by
            # the fallback lane, paying zeta the ordinary way. Theorem 2's
            # robustness arm is exactly this: a capped speculator degrades to
            # the baseline instead of degrading past it.
            self.n_refused_capacity += 1
            return ArbDecision("noop", reason="gamma capacity cap reached", key=key)

        self._reservations[key] = Reservation(
            key=key, model_class=model_class, target_node=target_node,
            opened_at=now, ttl_s=self.ttl_s)
        self.n_opened += 1
        return ArbDecision("prewarm", model_class=model_class, target_node=target_node,
                           key=key, reason="reservation opened")

    def mark_ready(self, key: tuple[int, int]) -> None:
        r = self._reservations.get(key)
        if r and r.state is ReservationState.PENDING:
            r.state = ReservationState.READY

    def promote(self, key: tuple[int, int], model_class: str) -> bool:
        """A real child arrived. Returns True only if a LIVE reservation for
        the SAME model class exists.

        The model_class check matters: a covering-but-miscalibrated prediction
        (the epsilon term in Theorem 2) reserved the wrong model, and claiming
        that as a hit would silently inflate the measured benefit.
        """
        r = self._reservations.get(key)
        if r is None or r.state not in (ReservationState.PENDING, ReservationState.READY):
            return False
        if r.model_class != model_class:
            return False
        r.state = ReservationState.PROMOTED
        self.n_promoted += 1
        return True

    def release(self, key: tuple[int, int]) -> ArbDecision:
        r = self._reservations.get(key)
        if r is None:
            return ArbDecision("noop", reason="unknown reservation", key=key)
        r.state = ReservationState.RELEASED
        return ArbDecision("release", model_class=r.model_class,
                           target_node=r.target_node, key=key, reason="released")

    def expire(self, now: float | None = None) -> list[ArbDecision]:
        """Reclaims capacity from predictions that never paid off.

        Without expiry the broker leaks: every mispredicted child would hold
        its slot forever and the gamma budget would fill with dead
        reservations, which looks identical to "the oracle is bad" while
        actually being a bookkeeping bug.
        """
        now = time.monotonic() if now is None else now
        out = []
        for key, r in list(self._reservations.items()):
            if r.state in (ReservationState.PENDING, ReservationState.READY) and r.is_expired(now):
                r.state = ReservationState.RELEASED
                self.n_released_expired += 1
                out.append(ArbDecision("release", model_class=r.model_class,
                                       target_node=r.target_node, key=key,
                                       reason="ttl expired"))
        return out

    # -- reporting ----------------------------------------------------------

    def stats(self) -> dict:
        return {
            "gamma": self.gamma,
            "capacity_slots": self.capacity_slots,
            "budget_slots": self.budget,
            "held_slots": self.held_slots,
            "n_opened": self.n_opened,
            "n_promoted": self.n_promoted,
            "n_released_expired": self.n_released_expired,
            "n_refused_capacity": self.n_refused_capacity,
            # None, not 0.0, when nothing was opened: a promotion rate over
            # zero attempts is undefined, and reporting 0.0 would read as
            # "the oracle was useless" rather than "there is no data".
            "promotion_rate": (self.n_promoted / self.n_opened) if self.n_opened else None,
        }
