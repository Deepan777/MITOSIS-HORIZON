"""Tests for sim/residency_engine.py: one per rule of the execution model."""
import math
import sys
from pathlib import Path

import pytest
from hypothesis import given, settings, strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mitosis.sim.residency_engine import (
    NO_MODEL, Simulator, Task, simulate, simulate_clairvoyant_eviction)


def chain(classes, service):
    services = service if isinstance(service, (list, tuple)) else [service] * len(classes)
    n = len(classes)
    return {i: Task(i, i - 1 if i else None, m, s, (i + 1,) if i + 1 < n else ())
            for i, (m, s) in enumerate(zip(classes, services))}


def perfect(tasks):
    return {i: tuple(tasks[c].model_class for c in t.children) for i, t in tasks.items()}


@st.composite
def trees(draw):
    n = draw(st.integers(2, 25))
    parent = [None] + [draw(st.integers(0, i - 1)) for i in range(1, n)]
    cls = [draw(st.sampled_from("abc")) for _ in range(n)]
    svc = [draw(st.floats(0.1, 50)) for _ in range(n)]
    return {i: Task(i, parent[i], cls[i], svc[i],
                    tuple(j for j in range(n) if parent[j] == i)) for i in range(n)}


@st.composite
def runs(draw):
    tasks = draw(trees())
    preds = {i: tuple(draw(st.lists(st.sampled_from("abc"), max_size=3))) for i in tasks}
    kw = dict(zeta=draw(st.floats(0.1, 100)), gamma=draw(st.sampled_from([0.1, .25, .5, .75, 1.])),
              predictions=preds, ttl=draw(st.sampled_from([1.0, 30.0, 500.0])),
              placement=draw(st.sampled_from(["round_robin", "eft"])), p_bar=10.0,
              reclaim=draw(st.booleans()))
    return tasks, kw


def test_promoted_child_pays_the_exposed_remainder():
    # a serves 0..., load of b starts with a's service. zeta 10, service 4.
    t = chain("ab", 4.0)
    on_demand = simulate(t, zeta=10.0, n_nodes=1)
    m = simulate(t, zeta=10.0, n_nodes=1, gamma=0.5, predictions=perfect(t))
    assert on_demand.makespan == pytest.approx(10 + 4 + 10 + 4)
    assert m.makespan == pytest.approx(10 + 4 + (10 - 4) + 4)
    assert m.setup_exposed_s == pytest.approx(10 + 6)
    assert m.hidden_s == pytest.approx(4)


def test_setup_shorter_than_parent_is_fully_hidden():
    t = chain("ab", 4.0)
    m = simulate(t, zeta=3.0, n_nodes=1, gamma=0.5, predictions=perfect(t))
    assert m.makespan == pytest.approx(3 + 4 + 4)


def test_second_task_waits_for_a_load_in_flight():
    # Two children of the same class land on one node: one load, both wait for it.
    t = {0: Task(0, None, NO_MODEL, 1.0, (1, 2)), 1: Task(1, 0, "a", 2.0, ()), 2: Task(2, 0, "a", 2.0, ())}
    m = simulate(t, zeta=10.0, n_nodes=1)
    assert m.cold_loads == 1 and m.makespan == pytest.approx(1 + 10 + 2)


@pytest.mark.parametrize("gamma,slots", [(0.10, 0), (0.25, 1), (0.50, 3), (0.75, 4), (1.00, 6)])
def test_cap_is_the_floor_of_gamma_S(gamma, slots):
    assert Simulator(chain("a", 1.0), zeta=1.0, gamma=gamma).budget == slots


def test_prediction_that_never_appears_is_charged():
    t = chain("a", 4.0)
    m = simulate(t, zeta=10.0, n_nodes=1, gamma=0.5, predictions={0: ("b",)}, ttl=50.0)
    assert (m.n_wasted_loads, m.wasted_load_s, m.n_expired) == (1, 10.0, 1)
    assert m.unpromoted_slot_s == pytest.approx(50.0)


def test_reservation_evicts_when_it_opens_and_the_reload_is_charged():
    # a, b resident; reserving c while b runs evicts a, which is then needed again.
    t = chain("aba", 5.0)
    m = simulate(t, zeta=1.0, n_nodes=1, gamma=0.5, predictions={1: ("c",)}, ttl=6.0)
    assert m.n_displacements == 1 and m.reload_s == pytest.approx(1.0)
    base = simulate(t, zeta=1.0, n_nodes=1)
    assert m.makespan > base.makespan


def test_ready_work_waits_for_a_held_slot_unless_reclaim_is_allowed():
    t = {0: Task(0, None, "a", 5.0, (1, 2)), 1: Task(1, 0, "b", 20.0, ()), 2: Task(2, 0, "c", 1.0, ())}
    kw = dict(zeta=1.0, n_nodes=1, gamma=0.5, predictions={0: ("d",)}, ttl=30.0)
    held, reclaimed = simulate(t, **kw), simulate(t, reclaim=True, **kw)
    assert held.blocked_s > 0 and reclaimed.blocked_s < held.blocked_s


def test_clairvoyant_eviction_beats_lru_on_the_textbook_sequence():
    t = chain("abcabcabc", 1.0)
    lru = simulate(t, zeta=1.0, n_nodes=1)
    opt, fixed = simulate_clairvoyant_eviction(t, zeta=1.0, n_nodes=1)
    assert fixed and lru.cold_loads == 9 and opt.cold_loads == 6  # MIN with 2 slots


@settings(max_examples=150, deadline=None)
@given(runs())
def test_invariants(run):
    tasks, kw = run
    m = simulate(tasks, **kw)
    assert m.max_hidden_excess_s <= 1e-6                       # hidden <= parent's service
    assert m.max_held <= math.floor(kw["gamma"] * 6 + 1e-9)
    assert m.n_opened == m.n_promoted + m.n_expired            # every reservation ends once
    assert m.setup_work_s == pytest.approx(kw["zeta"] * (m.cold_loads + m.n_spec_loads))
    assert m.n_wasted_loads <= m.n_spec_loads
    longest = {}
    for i in sorted(tasks):
        longest[i] = tasks[i].service_s + (longest[tasks[i].parent] if i else 0.0)
    assert m.makespan >= max(longest.values()) - 1e-6


@settings(max_examples=80, deadline=None)
@given(runs())
def test_gamma_zero_is_exactly_reactive(run):
    tasks, kw = run
    m = simulate(tasks, **{**kw, "gamma": 0.0})
    base = simulate(tasks, zeta=kw["zeta"], placement=kw["placement"], p_bar=kw["p_bar"])
    assert (m.makespan, m.setup_work_s) == (base.makespan, base.setup_work_s)


@settings(max_examples=150, deadline=None)
@given(st.lists(st.sampled_from("abc"), min_size=2, max_size=20), st.floats(0.05, 20))
def test_chain_speedup_respects_the_ceiling(classes, rho):
    """Eq. (13) generalised to zeta < p, and its limit (rho + 1)/max(rho, 1).
    One node with a slot for every class, so only the timing differs."""
    t = chain(classes, 1.0)
    kw = dict(zeta=rho, n_nodes=1, residency=3, slots=2)
    base = simulate(t, **kw)
    m = simulate(t, gamma=1.0, predictions=perfect(t), **kw)
    s, n = base.cold_loads, len(classes)
    ceiling = (s * rho + n) / (s * max(0.0, rho - 1) + n)
    assert base.makespan / m.makespan <= ceiling + 1e-9
    assert ceiling <= (rho + 1) / max(rho, 1) + 1e-9
