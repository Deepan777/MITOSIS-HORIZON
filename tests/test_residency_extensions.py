"""Options added for the revision: cost test, chained reservations, sibling batches."""
import math

import pytest

from mitosis.sim.residency_engine import Task, simulate


def chain(classes, p=1.0):
    n = len(classes)
    return {i: Task(i, i - 1 if i else None, m, p, (i + 1,) if i + 1 < n else ()) for i, m in enumerate(classes)}


KW = dict(zeta=3.0, p_bar=1.0, n_nodes=1, residency=3, slots=1, gamma=1.0, placement="eft")


def test_chained_reservation_hides_two_parents():
    t = chain("abc")
    near = {0: ("b",), 1: ("c",)}
    one = simulate(t, predictions=near, ttl=50, **KW)
    two = simulate(t, predictions=near, far={0: ("c",)}, ttl=50, **KW)
    assert one.makespan == pytest.approx(3 + 1 + 2 + 1 + 2 + 1)
    # c starts loading with a, so it is ready before b finishes
    assert two.makespan == pytest.approx(3 + 1 + 2 + 1 + 0 + 1)


def test_admission_test_can_refuse_everything():
    t = chain("abc")
    m = simulate(t, predictions={0: ("b",), 1: ("c",)}, admit=lambda *a: False, **KW)
    assert m.n_refused_cost == 2 and m.n_opened == 0
    assert m.makespan == pytest.approx(simulate(t, **{**KW, "gamma": 0.0}).makespan)


def test_probability_reaches_the_admission_test():
    seen = []
    simulate(chain("ab"), predictions={0: (("b", 0.7),)}, admit=lambda s, v, m, q, n, victim: seen.append((v, m, q, victim)) or True, **KW)
    assert seen == [(0, "b", 0.7, None)]


def test_far_reservation_that_never_matches_expires():
    m = simulate(chain("aa", p=100.0), far={0: ("z",)}, ttl=5.0, **KW)
    assert m.n_expired == 1 and m.n_wasted_loads == 1


def test_batch_serves_every_task_and_keeps_a_node_busy():
    t = {0: Task(0, None, "a", 1.0, (1, 2, 3))} | {i: Task(i, 0, m, 1.0, ()) for i, m in ((1, "b"), (2, "a"), (3, "c"))}
    m = simulate(t, zeta=2.0, p_bar=1.0, n_nodes=2, residency=1, slots=1, placement="batch")
    assert math.isfinite(m.makespan) and m.n_tasks == 4
    assert m.makespan == pytest.approx(3 + 1 + 3)      # a stays, b on the empty node, c after a


def test_popularity_eviction_drops_the_rare_class():
    t = chain("abca")
    kw = {**KW, "residency": 2, "gamma": 0.0}
    keep = simulate(t, class_share={"a": .8, "b": .1, "c": .1}, **kw)
    drop = simulate(t, **kw)
    assert keep.cold_loads == 3 and drop.cold_loads == 4


def test_join_waits_for_all_predecessors():
    t = {0: Task(0, None, "a", 1.0, (1, 2)), 1: Task(1, 0, "a", 5.0, (3,)), 2: Task(2, 0, "a", 1.0, ()),
         3: Task(3, 1, "a", 1.0, (), after=(2,))}
    kw = dict(zeta=0.0, p_bar=1.0, n_nodes=2, residency=2, slots=2)
    assert simulate(t, **kw).makespan == pytest.approx(7)
    t[1] = Task(1, 0, "a", 1.0, (3,))
    t[2] = Task(2, 0, "a", 5.0, ())
    m = simulate(t, **kw)
    assert m.makespan == pytest.approx(7) and m.n_tasks == 4


def test_warm_pool_uses_free_slots_only_and_each_class_once():
    t = chain("ab")
    m = simulate(t, warm=("a", "b", "c", "d"), **{**KW, "gamma": 0.0})
    assert m.makespan == pytest.approx(3 + 1 + 1)      # b was ready before a finished
    assert m.cold_loads == 1 and m.n_spec_loads == 2   # b and c fit beside a, d does not
    assert m.n_wasted_loads == 1
