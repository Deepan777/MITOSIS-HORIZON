"""Discrete-event execution of a pre-sampled workflow against a scheduler
policy, on a small continuum substrate with SimPy Resources standing in for
per-node capacity slots. Produces a makespan and a full zeta-payment ledger
(critical-path vs hidden-behind-parent) -- the two quantities Theorem 1 and
Theorem 2 are about.

This is intentionally the SIMPLEST engine that makes the theorems'
mechanisms real: (1) zeta must be paid when a required model is not
resident, (2) a structure-oblivious scheduler only discovers that
requirement when the node becomes ready, (3) HORIZON can start paying zeta
earlier, concurrently with the parent's own remaining service time, IF its
predictor correctly anticipated the child.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import simpy

from mitosis.model.substrate import ContinuumSubstrate
from mitosis.model.types import Role
from mitosis.sim.predictor import Predictor
from mitosis.sim.schedulers import HorizonScheduler, PlacementDecision, PrewarmAllOracle, StructureObliviousLRU
from mitosis.sim.workload import SampledWorkflow


@dataclass
class RunResult:
    makespan: float
    total_zeta_paid: float
    zeta_on_critical_path: float
    zeta_hidden: float
    n_nodes: int
    n_zeta_events: int
    n_hits: int = 0        # HORIZON only: reservations that matched truth
    n_predictions: int = 0  # HORIZON only: total anticipatory predictions made


def run_workflow(
    workflow: SampledWorkflow,
    substrate: ContinuumSubstrate,
    scheduler: StructureObliviousLRU | PrewarmAllOracle | HorizonScheduler,
    seed: int,
    predictor: Predictor | None = None,
) -> RunResult:
    env = simpy.Environment()
    rng = np.random.default_rng(seed + 1)
    pwg = workflow.pwg
    resources = {nid: simpy.Resource(env, capacity=n.capacity_slots) for nid, n in substrate.nodes.items()}

    result = RunResult(makespan=0.0, total_zeta_paid=0.0, zeta_on_critical_path=0.0,
                        zeta_hidden=0.0, n_nodes=pwg.n_nodes(), n_zeta_events=0)
    done_events: dict[int, simpy.Event] = {n: env.event() for n in pwg.g.nodes}

    parent_of: dict[int, int | None] = {pwg.root: None}
    local_idx_of: dict[int, int] = {pwg.root: 0}
    for parent_id, frag in workflow.fragments_by_parent.items():
        children = sorted(pwg.g.successors(parent_id))
        for local_idx, child_id in enumerate(children):
            parent_of[child_id] = parent_id
            local_idx_of[child_id] = local_idx

    def pay_zeta(node_id: str, model_class: str, on_critical_path: bool) -> None:
        pass  # accounting only; actual timeout happens at call site

    def node_process(node_id: int):
        parent_id = parent_of.get(node_id)
        if parent_id is not None:
            yield done_events[parent_id]
        label = pwg.label(node_id)

        is_horizon = isinstance(scheduler, HorizonScheduler)
        if is_horizon and parent_id is not None:
            decision, hit = scheduler.promote_or_fallback(
                parent_id, local_idx_of[node_id], label, substrate, env.now
            )
            result.n_predictions += 1
            result.n_hits += int(hit)
        else:
            if isinstance(scheduler, PrewarmAllOracle):
                decision = scheduler.place(label, substrate, env.now)
            else:
                decision = scheduler.place(label, substrate, env.now)  # type: ignore[union-attr]

        with resources[decision.node_id].request() as req:
            yield req
            if decision.zeta_paid > 0:
                result.total_zeta_paid += decision.zeta_paid
                result.zeta_on_critical_path += decision.zeta_paid
                result.n_zeta_events += 1
                yield env.timeout(decision.zeta_paid)
            service_time = max(label.demand.total_wall_s_estimate, 0.05)

            # HORIZON: kick off anticipatory reservations for this node's
            # TRUE children now, concurrently with this node's own service
            # time -- this is the latency-hiding mechanism itself.
            if is_horizon and node_id in workflow.fragments_by_parent and predictor is not None:
                true_frag = workflow.fragments_by_parent[node_id]
                pred_set = predictor.predict(label, true_frag, rng)
                for local_idx, pc in enumerate(pred_set.children):
                    if local_idx >= true_frag.n_children:
                        continue
                    res = scheduler.begin_reservation(  # type: ignore[union-attr]
                        node_id, local_idx, pc.model_class, substrate, env.now
                    )
                    if res is not None and res.zeta_duration > 0:
                        result.total_zeta_paid += res.zeta_duration
                        result.zeta_hidden += res.zeta_duration
                        result.n_zeta_events += 1

            yield env.timeout(service_time)
        pwg.mark_running(node_id)
        pwg.complete(node_id, output=f"out_{node_id}")
        done_events[node_id].succeed()
        result.makespan = max(result.makespan, env.now)

    if isinstance(scheduler, PrewarmAllOracle):
        all_models = {lbl.model_class for _, frag in workflow.fragments_by_parent.items()
                      for lbl in frag.node_labels}
        prewarm_cost = scheduler.prewarm(substrate, sorted(all_models))
        result.total_zeta_paid += prewarm_cost
        result.zeta_on_critical_path += 0.0  # prewarm happens "before t=0", not on this run's clock
        result.n_zeta_events += 1

    if isinstance(scheduler, HorizonScheduler):
        scheduler.total_slots_hint = sum(n.capacity_slots for n in substrate.nodes.values())

    for node_id in pwg.g.nodes:
        env.process(node_process(node_id))

    env.run()
    return result
