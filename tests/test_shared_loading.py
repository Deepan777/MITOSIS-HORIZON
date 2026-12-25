"""Loads that slow each other (experiments/e14_live_branching/shared.py)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/e14_live_branching"))
from shared import Shared

from mitosis.model.kernel import SyntheticKernel
from mitosis.sim.residency_engine import Simulator, Task, tasks_from_sampled
from mitosis.sim.workload import sample_workflow

KERNEL = SyntheticKernel(entropy_bits_target=1.6, max_children=4, max_depth=7)


def two(a, b, n_nodes):
    """Root on no model, then two children of different classes, each needing a 10 s load."""
    T = {0: Task(0, None, "none", 1.0, (1, 2)), 1: Task(1, 0, "x", 5.0, ()), 2: Task(2, 0, "y", 5.0, ())}
    return Shared(T, a=a, b=b, zeta=10.0, n_nodes=n_nodes, placement="eft").run().makespan


def test_two_loads_at_once_take_longer_by_the_stated_factor():
    assert two(0, 0, 2) == pytest.approx(16)
    assert two(0.9, 0.5, 2) == pytest.approx(1 + 10 * 1.5 + 5)      # on two nodes
    assert two(0.9, 0.5, 1) == pytest.approx(1 + 10 * 1.9 + 5)      # on one node


def test_partial_overlap():
    """Second load starts 4 s into the first: 6 s are left and take 12, so it ends at 17 s; the second has then 4 s left."""
    T = {0: Task(0, None, "none", 1.0, (1,)), 1: Task(1, 0, "x", 5.0, ()), 2: Task(2, None, "none", 5.0, (3,)), 3: Task(3, 2, "y", 5.0, ())}
    s = Shared(T, a=1.0, b=1.0, zeta=10.0, n_nodes=2, placement="eft")
    s.run()
    assert s.trace[1]["start"] == pytest.approx(5 + 12)
    assert s.trace[3]["start"] == pytest.approx(17 + 4)


@pytest.mark.parametrize("rho", [0.25, 1.13, 9.69])
def test_without_slow_down_it_is_the_original(rho):
    for seed in range(40):
        T = tasks_from_sampled(sample_workflow(KERNEL, f"s{seed}", seed))
        kids = {i: tuple(T[c].model_class for c in t.children if T[c].model_class != "none") for i, t in T.items()}
        kw = dict(zeta=rho * 40, p_bar=40.0, placement="eft", predictions=kids, gamma=1.0, ttl=2 * (rho + 1) * 40, warm=("model-0", "model-1"))
        assert Shared(T, a=0, b=0, **kw).run() == Simulator(T, **kw).run()
