#!/usr/bin/env python3
"""The simulator with loads that slow each other (protocol B9, exploratory).
A load progresses at rate 1 / (1 + a * other loads on the node + b * loads on other nodes)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mitosis.sim.residency_engine import Simulator

A, B = 0.56, 0.39          # least squares on the main-stage loads (contention.py)


class Shared(Simulator):
    def __init__(self, tasks, a=A, b=B, **kw):
        super().__init__(tasks, **kw)
        self.a, self.b = a, b
        self.active = {}                       # id(copy) -> [copy, node, finish time, slow-down]
        self.version, self.n_wait, self.waiting, self.now_ = 0, 0, {}, 0.0

    def _changed(self, t):
        """The set of running loads changed at t: rescale what is left of each, announce the next to finish."""
        for x in self.active.values():
            same = sum(y[1] == x[1] for y in self.active.values()) - 1
            slow = 1 + self.a * same + self.b * (len(self.active) - 1 - same)
            if slow != x[3]:
                x[2], x[3] = t + (x[2] - t) * slow / x[3], slow
        self.version += 1
        if self.active:
            self._at(max(t, min(x[2] for x in self.active.values())), self._tick, self.version)

    def _tick(self, t, version):
        if version != self.version:
            return
        ready = [k for k, x in self.active.items() if x[2] <= t]
        copies = [self.active.pop(k)[0] for k in ready]
        self._changed(t)
        served = []
        for c in copies:
            c.is_ready, c.ready_at = True, t
            served += [(*w, c) for w in self.waiting.pop(id(c), [])]
        for _, asked, n, tid, c in sorted(served, key=lambda w: w[0]):     # in the order they were granted
            self.m.setup_exposed_s += t - asked
            self._serve(t, n, tid, c)

    # hooks of the simulator
    def _load(self, n, m, t, speculative):
        self.now_ = t
        return super()._load(n, m, t, speculative)

    def _load_started(self, n, m, c):
        c.is_ready = False
        self.active[id(c)] = [c, n, c.ready_at, 1.0]
        self._changed(c.load_start)

    def _dropped(self, n, m, c):
        if self.active.pop(id(c), None):       # evicted while still loading
            self._changed(self.now_)

    def _when_loaded(self, t, n, tid, c):
        if c.is_ready:
            self._serve(t, n, tid, c)
        else:
            self.n_wait += 1
            self.waiting.setdefault(id(c), []).append((self.n_wait, t, n, tid))
