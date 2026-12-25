"""Discrete-event simulator of model residency with anticipatory reservations.

Replaces `sim/engine.py` for every result from the first revision onwards. The
old engine is kept unchanged so the originally published numbers can still be
regenerated. It started a promoted child at once even if the child's model was
still loading, so it never charged the exposed setup time of Eq. (4).

Rules:
  * a model is usable only once its load has finished;
  * a class in use, or held by a live reservation, cannot be evicted;
  * a reservation occupies a residency slot from the moment it opens, may evict
    to get one, and expires at its deadline;
  * at most floor(gamma * S) reservations are live at any instant;
  * placement counters belong to one run, and reservations have their own.
"""
from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass, field

NO_MODEL = "none"
MIN_SERVICE_S = 0.05
_EPS = 1e-9


@dataclass(frozen=True)
class Task:
    task_id: int
    parent: int | None
    model_class: str
    service_s: float
    children: tuple[int, ...]
    after: tuple[int, ...] = ()       # further predecessors of a join; ready when all have finished


def tasks_from_sampled(workflow) -> dict[int, Task]:
    """View a `sim.workload.SampledWorkflow` as plain tasks."""
    g, label = workflow.pwg.g, workflow.pwg.label
    out = {}
    for n in g.nodes:
        preds = list(g.predecessors(n))
        lbl = label(n)
        out[n] = Task(n, preds[0] if preds else None, lbl.model_class,
                      max(lbl.demand.total_wall_s_estimate, MIN_SERVICE_S),
                      tuple(sorted(g.successors(n))))
    return out


@dataclass
class _Copy:
    """One model class held in one residency slot."""

    load_start: float
    ready_at: float
    speculative: bool        # loaded for a reservation, not for a waiting task
    pins: int = 0            # running tasks + live reservations
    last_use: int = 0
    used: bool = False       # some task has run on it


@dataclass
class _Reservation:
    parent: int
    model_class: str
    node: int
    opened_at: float
    copy: _Copy
    loaded: bool             # this reservation started the load itself
    live: bool = True


@dataclass
class _Node:
    copies: dict[str, _Copy] = field(default_factory=dict)
    queue: deque = field(default_factory=deque)
    running: int = 0
    blocked: list = field(default_factory=list)
    displaced: set[str] = field(default_factory=set)
    grants: list[str] = field(default_factory=list)


@dataclass
class Metrics:
    makespan: float = 0.0
    n_tasks: int = 0
    cold_loads: int = 0               # loads a ready task had to start itself
    setup_exposed_s: float = 0.0      # time tasks spent waiting for a model to load
    setup_work_s: float = 0.0         # all loads, speculative or not
    n_predicted: int = 0
    n_opened: int = 0
    n_spec_loads: int = 0
    n_promoted: int = 0
    n_expired: int = 0
    n_refused_cap: int = 0
    n_refused_no_slot: int = 0
    n_refused_cost: int = 0           # refused by the test of Eq. (8)
    n_promoted_then_evicted: int = 0
    n_wasted_loads: int = 0
    wasted_load_s: float = 0.0
    unpromoted_slot_s: float = 0.0
    n_displacements: int = 0
    reload_s: float = 0.0             # reloads of classes a reservation displaced
    blocked_s: float = 0.0            # ready work waiting because every slot was pinned
    hidden_s: float = 0.0             # setup overlapped by the parent, own load only
    max_hidden_excess_s: float = 0.0  # overlap beyond the parent's service (must be 0)
    max_held: int = 0

    @property
    def speculation_cost_s(self) -> float:
        """W of Eq. (7): wasted loads, slot-time never promoted, reloads."""
        return self.wasted_load_s + self.unpromoted_slot_s + self.reload_s


class Simulator:
    def __init__(self, tasks: dict[int, Task], *, zeta: float | dict[str, float], n_nodes: int = 3,
                 residency: int = 2, slots: int = 2, gamma: float = 0.0,
                 predictions: dict[int, tuple[str, ...]] | None = None,
                 ttl: float = math.inf, placement: str = "round_robin",
                 p_bar: float = 1.0, reclaim: bool = False,
                 future: list[list[str]] | None = None,
                 far: dict[int, tuple] | None = None, admit=None,
                 class_share: dict[str, float] | None = None, warm: tuple[str, ...] = ()):
        if residency < slots:
            raise ValueError("residency < slots can leave a running task with no evictable class")
        if placement not in ("round_robin", "eft", "batch"):
            raise ValueError(placement)
        self.tasks, self.zeta = tasks, zeta
        self.R, self.C, self.N = residency, slots, n_nodes
        # The small constant only absorbs float error (0.7 * 10 = 6.999...).
        self.budget = math.floor(gamma * n_nodes * residency + 1e-9)
        self.predictions = predictions or {}
        self.ttl, self.placement, self.p_bar = ttl, placement, p_bar
        self.reclaim, self.future = reclaim, future
        # Extensions, all off by default:
        #   far          predicted classes of grandchildren (chained anticipation)
        #   admit        admission test of Eq. (8): admit(sim, tid, class, q, node, victim)
        #   class_share  evict the class that is least common in training, not the least recent
        self.far, self.admit, self.class_share = far or {}, admit, class_share
        self.trace: dict[int, dict] = {}
        self.warm = warm                  # classes loaded once at arrival, into free slots only
        self.joins: dict[int, list[int]] = {}
        for i, x in tasks.items():
            for a in x.after:
                self.joins.setdefault(a, []).append(i)
        self.nodes = [_Node() for _ in range(n_nodes)]
        self.live: dict[int, list[_Reservation]] = {}
        self.held = 0
        self.rr_task = self.rr_res = 0
        self.use_clock = self._seq = 0
        self.heap: list = []
        self.m = Metrics(n_tasks=len(tasks))
        self.finish: dict[int, float] = {}

    # -- events --------------------------------------------------------------

    def _at(self, t: float, fn, *args) -> None:
        self._seq += 1
        heapq.heappush(self.heap, (t, self._seq, fn, args))

    # -- hooks: the live executor replaces these; everything else is shared -----

    def _zeta(self, m: str) -> float:
        return self.zeta[m] if isinstance(self.zeta, dict) else self.zeta

    def _load_started(self, n: int, m: str, c: _Copy) -> None:
        pass

    def _dropped(self, n: int, m: str, c: _Copy) -> None:
        pass

    def _when_loaded(self, t: float, n: int, tid: int, c: _Copy) -> None:
        start = max(t, c.ready_at)
        self.m.setup_exposed_s += start - t
        if start > t + _EPS:
            self._at(start, self._serve, n, tid, c)
        else:
            self._serve(t, n, tid, c)

    def _run_service(self, t: float, n: int, tid: int, c: _Copy | None) -> None:
        self._at(t + self.tasks[tid].service_s, self._complete, n, tid, c)

    def run(self) -> Metrics:
        for tid in sorted(self.tasks):
            if self.tasks[tid].parent is None:
                self._at(0.0, self._materialise, tid)
        if self.warm:
            self._at(0.0, self._warm_pool)
        while self.heap:
            t, _, fn, args = heapq.heappop(self.heap)
            fn(t, *args)
        if len(self.finish) != len(self.tasks):
            raise RuntimeError(f"{len(self.tasks) - len(self.finish)} tasks never finished")
        for node in self.nodes:
            for m, c in node.copies.items():
                self._retire(m, c)
        self.m.makespan = max(self.finish.values())
        return self.m

    def _warm_pool(self, t: float) -> None:
        for m in self.warm:
            if any(m in node.copies for node in self.nodes):
                continue
            n = min(range(self.N), key=lambda n: (len(self.nodes[n].copies), n))
            if len(self.nodes[n].copies) >= self.R:
                return
            self._load(n, m, t, speculative=True)
            self.m.n_spec_loads += 1

    # -- residency -----------------------------------------------------------

    def _retire(self, m: str, c: _Copy) -> None:
        if c.speculative and not c.used:
            self.m.n_wasted_loads += 1
            self.m.wasted_load_s += self._zeta(m)

    def _victim(self, n: int) -> str | None:
        free = [m for m, c in self.nodes[n].copies.items() if c.pins == 0]
        if not free:
            return None
        if self.future is not None:
            ahead = self.future[n][len(self.nodes[n].grants):]
            return max(sorted(free), key=lambda m: ahead.index(m) if m in ahead else len(ahead) + 1)
        if self.class_share is not None:
            return min(free, key=lambda m: (self.class_share.get(m, 0.0), self.nodes[n].copies[m].last_use))
        return min(free, key=lambda m: self.nodes[n].copies[m].last_use)

    def _load(self, n: int, m: str, t: float, speculative: bool) -> _Copy | None:
        """Start loading `m` on node `n`, evicting if needed. None if every slot is pinned."""
        node = self.nodes[n]
        if len(node.copies) >= self.R:
            v = self._victim(n)
            if v is None:
                return None
            old = node.copies.pop(v)
            self._retire(v, old)
            self._dropped(n, v, old)
            if speculative:
                self.m.n_displacements += 1
                node.displaced.add(v)
        if m in node.displaced:
            node.displaced.discard(m)
            self.m.reload_s += self._zeta(m)
        self.use_clock += 1
        c = node.copies[m] = _Copy(t, t + self._zeta(m), speculative, last_use=self.use_clock)
        self.m.setup_work_s += self._zeta(m)
        self._load_started(n, m, c)
        return c

    # -- placement -----------------------------------------------------------

    def _place(self, m: str) -> int:
        k = self.rr_task
        self.rr_task += 1
        if self.placement == "round_robin" or m == NO_MODEL:
            return k % self.N
        return min(((k + i) % self.N for i in range(self.N)), key=lambda n: self._est_start(n, m))

    def _est_start(self, n: int, m: str) -> float:
        node = self.nodes[n]
        outstanding = node.running + len(node.queue)
        wait = max(0, outstanding - self.C + 1) * self.p_bar / self.C
        if self.placement == "batch" and outstanding >= self.C:
            # also count loads in progress and loads that queued tasks will need
            queued = {self.tasks[i].model_class for i, _ in node.queue} - set(node.copies) - {NO_MODEL}
            wait += (sum(max(0.0, c.ready_at - self.now) for c in node.copies.values())
                     + sum(self._zeta(q) for q in queued)) / self.C
        c = node.copies.get(m)
        load = self._zeta(m) if c is None else max(0.0, c.ready_at - self.now)
        return max(wait, load) if c is not None else wait + load

    # -- task life cycle -------------------------------------------------------

    def _materialise(self, t: float, tid: int) -> None:
        self.now = t
        task = self.tasks[tid]
        res = self._claim(task.parent, task.model_class)
        if res is None and self.far and task.parent is not None:
            res = self._claim(self.tasks[task.parent].parent, task.model_class)
        n = self._place(task.model_class)
        if res is not None:
            self._close(res)
            self.m.n_promoted += 1
            self.use_clock += 1
            res.copy.last_use = self.use_clock
            n = res.node
            if res.loaded:
                overlap = min(self._zeta(task.model_class), t - res.copy.load_start)
                self.m.hidden_s += overlap
                self.m.max_hidden_excess_s = max(
                    self.m.max_hidden_excess_s, overlap - self.tasks[task.parent].service_s)
        self.trace[tid] = {"node": n, "ready": t, "promoted": res is not None, "cold": False}
        self.nodes[n].queue.append((tid, res.copy if res else None))
        if res is not None:
            self._wake(n, t)
        self._dispatch(n, t)

    def _claim(self, owner: int | None, m: str) -> _Reservation | None:
        return next((r for r in self.live.get(owner, ()) if r.live and r.model_class == m), None)

    def _dispatch(self, n: int, t: float) -> None:
        node = self.nodes[n]
        while node.running < self.C and node.queue:
            tid, promised = node.queue.popleft()
            node.running += 1
            self._grant(n, tid, promised, t, t)

    def _grant(self, n: int, tid: int, promised, t: float, granted_at: float) -> None:
        """The task holds an execution slot; get its model, then serve."""
        node, m = self.nodes[n], self.tasks[tid].model_class
        if m == NO_MODEL:
            self._serve(t, n, tid, None)
            return
        c = node.copies.get(m)
        if promised is not None and c is not promised:
            self.m.n_promoted_then_evicted += 1
        if c is None:
            c = self._load(n, m, t, speculative=False)
            if c is None and self.reclaim:
                self._reclaim_one(n, t)
                c = self._load(n, m, t, speculative=False)
            if c is None:
                node.blocked.append((tid, granted_at))
                return
            self.m.cold_loads += 1
            self.trace[tid]["cold"] = True
        node.grants.append(m)
        self.m.blocked_s += t - granted_at
        c.pins += 1
        c.used = True
        self.use_clock += 1
        c.last_use = self.use_clock
        self._when_loaded(t, n, tid, c)

    def _serve(self, t: float, n: int, tid: int, c: _Copy | None) -> None:
        self.trace[tid]["start"] = t
        for guesses, ttl in ((self.predictions, self.ttl), (self.far, self.ttl + self.p_bar)):
            for g in guesses.get(tid, ()):
                m, q = g if isinstance(g, tuple) else (g, 1.0)
                self._reserve(tid, m, t, q, ttl)
        self._run_service(t, n, tid, c)

    def _complete(self, t: float, n: int, tid: int, c: _Copy | None) -> None:
        self.finish[tid] = t
        if self.joins:
            self._release_joins(t, tid)
        self.nodes[n].running -= 1
        if c is not None:
            c.pins -= 1
        self._wake(n, t)
        self._dispatch(n, t)
        kids = [k for k in self.tasks[tid].children if all(a in self.finish for a in self.tasks[k].after)]
        if self.placement == "batch":
            # Ready siblings are assigned together, least loading and waiting first (min-min).
            self.now, left = t, list(kids)
            while left:
                best = min(left, key=lambda k: (min(self._est_start(i, self.tasks[k].model_class)
                                                    for i in range(self.N)), k))
                left.remove(best)
                self._materialise(t, best)
        else:
            for child in kids:
                self._materialise(t, child)

    def _release_joins(self, t: float, tid: int) -> None:
        for k in self.joins.get(tid, ()):
            x = self.tasks[k]
            if x.parent in self.finish and x.parent != tid and all(a in self.finish for a in x.after):
                self._at(t, self._materialise, k)

    def _wake(self, n: int, t: float) -> None:
        waiting, self.nodes[n].blocked = self.nodes[n].blocked, []
        for tid, granted_at in waiting:
            self._grant(n, tid, None, t, granted_at)

    # -- reservations --------------------------------------------------------

    def _reserve(self, parent: int, m: str, t: float, q: float = 1.0, ttl: float | None = None) -> None:
        ttl = self.ttl if ttl is None else ttl
        self.m.n_predicted += 1
        if self.held >= self.budget:
            self.m.n_refused_cap += 1
            return
        first = self.rr_res
        self.rr_res += 1
        order = [(first + i) % self.N for i in range(self.N)]
        if self.placement != "round_robin":
            if any(m in node.copies for node in self.nodes):
                return  # Algorithm 1, line 4: no admission needed
            order.sort(key=lambda n: self.nodes[n].running + len(self.nodes[n].queue))
        for n in order:
            c, loaded = self.nodes[n].copies.get(m), False
            if c is None:
                full = len(self.nodes[n].copies) >= self.R
                v = self._victim(n) if full else None
                if full and v is None:
                    continue
                if self.admit is not None and not self.admit(self, parent, m, q, n, v):
                    self.m.n_refused_cost += 1
                    return
                c, loaded = self._load(n, m, t, speculative=True), True
            if c is not None:
                break
        else:
            self.m.n_refused_no_slot += 1
            return
        c.pins += 1
        r = _Reservation(parent, m, n, t, c, loaded)
        self.live.setdefault(parent, []).append(r)
        self.held += 1
        self.m.max_held = max(self.m.max_held, self.held)
        self.m.n_opened += 1
        self.m.n_spec_loads += loaded
        if math.isfinite(ttl):
            self._at(t + ttl, self._expire, r)

    def _close(self, r: _Reservation) -> None:
        r.live = False
        r.copy.pins -= 1
        self.held -= 1

    def _expire(self, t: float, r: _Reservation) -> None:
        if not r.live:
            return
        self._close(r)
        self.m.n_expired += 1
        self.m.unpromoted_slot_s += t - r.opened_at
        self._wake(r.node, t)

    def _reclaim_one(self, n: int, t: float) -> None:
        mine = [r for rs in self.live.values() for r in rs if r.live and r.node == n]
        if mine:
            r = min(mine, key=lambda r: r.opened_at)
            for s in [s for s in mine if s.copy is r.copy]:
                self._close(s)
                self.m.n_expired += 1
                self.m.unpromoted_slot_s += t - s.opened_at


def simulate(tasks: dict[int, Task], **kw) -> Metrics:
    return Simulator(tasks, **kw).run()


def simulate_clairvoyant_eviction(tasks: dict[int, Task], *, max_passes: int = 10,
                                  **kw) -> tuple[Metrics, bool]:
    """Evict the class used furthest ahead in each node's own realised order.

    The order depends on the schedule, which depends on the evictions, so the
    run is repeated on its own realised order until that order stops changing.
    Returns the metrics and whether a fixed point was reached. This minimises
    misses for each node's sequence; it is not a bound on makespan.
    """
    sim = Simulator(tasks, **kw)
    sim.run()
    for _ in range(max_passes):
        future = [n.grants for n in sim.nodes]
        sim = Simulator(tasks, future=future, **kw)
        sim.run()
        if [n.grants for n in sim.nodes] == future:
            return sim.m, True
    return sim.m, False
