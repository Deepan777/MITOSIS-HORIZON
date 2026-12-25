#!/usr/bin/env python3
"""Corrected headline comparison (revision protocol, Part A).

Every run is written to raw_results.csv.gz, including workflows the published
analysis excluded, so exclusion thresholds can be compared afterwards.
"""
from __future__ import annotations

import csv
import gzip
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import numpy as np

from analysis.manifest import write_manifest
from mitosis.eo.conformal import ConformalExpansionOracle
from mitosis.eo.corpus import ExpansionExample
from mitosis.model.kernel import SyntheticKernel
from mitosis.model.types import Role
from mitosis.sim.residency_engine import (
    NO_MODEL, simulate, simulate_clairvoyant_eviction, tasks_from_sampled)
from mitosis.sim.workload import sample_workflow

OUT = Path(__file__).resolve().parent
CLASSES = ("model-0", "model-1", "model-2")
KERNEL = SyntheticKernel(entropy_bits_target=1.6, max_children=4, max_depth=7,
                         model_switch_prob=0.65, model_classes=CLASSES)
RHOS = (0.25, 0.5, 1.13, 2.0, 4.0, 9.69)
SEEDS = range(200)
FIT_SEEDS = range(10_000, 11_000)      # first 800 fit, last 200 calibrate
GAMMA, DELTA, EPS = 0.5, 0.1, 0.188
SWEEP_GAMMA, SWEEP_DELTA, SWEEP_RHO = (0.10, 0.25, 0.50, 0.75, 1.00), 0.088, (1.13, 9.69)


def mean_service() -> float:
    """p_bar exactly as the published experiment computes it."""
    rng = np.random.default_rng(999)
    return float(np.mean([l.demand.total_wall_s_estimate for _ in range(4000)
                          for l in KERNEL.sample_fragment(Role.PLANNER, 1, rng).node_labels]))


def depths(w) -> dict[int, int]:
    d = {w.pwg.root: 0}
    for n in sorted(w.pwg.g.nodes):
        for c in w.pwg.g.successors(n):
            d[c] = d[n] + 1
    return d


def expansions(seed: int) -> list[ExpansionExample]:
    w = sample_workflow(KERNEL, f"fit-{seed}", seed)
    d, out = depths(w), []
    for n in sorted(w.pwg.g.nodes):
        l, f = w.pwg.label(n), w.fragments_by_parent[n]
        out.append(ExpansionExample(f"fit-{seed}", n, l.role, l.model_class, d[n], 0, 0,
                                    tuple(x.role for x in f.node_labels),
                                    tuple(x.model_class for x in f.node_labels)))
    return out


def injected(tasks, seed: int, delta: float, eps: float, leaf_always_child=False):
    """Published error model. One stream per (seed, node), whatever the policy or rho."""
    out = {}
    for tid, t in tasks.items():
        rng = np.random.default_rng([seed, tid])
        covered = rng.random() >= delta
        guess = CLASSES[rng.integers(3)]
        truth = [tasks[c].model_class for c in t.children]
        if not covered or (leaf_always_child and not truth):
            out[tid] = (guess,)
            continue
        pred = []
        for m in truth:
            wrong, pick = rng.random() < eps, rng.integers(2)
            pred.append([c for c in CLASSES if c != m][pick] if wrong else m)
        out[tid] = tuple(pred)
    return out


_oracle = _p_bar = None


def init(oracle, p_bar):
    global _oracle, _p_bar
    _oracle, _p_bar = oracle, p_bar


def one_seed(seed: int) -> list[dict]:
    w = sample_workflow(KERNEL, f"s{seed}", seed)
    tasks = tasks_from_sampled(w)
    d = depths(w)
    fitted = {}
    for n in tasks:
        l = w.pwg.label(n)
        top = _oracle.predict_set(l.role, l.model_class, d[n])[0][0]
        fitted[n] = tuple(m for _, m in top)
    paper = injected(tasks, seed, DELTA, EPS)
    sweep = injected(tasks, seed, SWEEP_DELTA, EPS)
    leafy = injected(tasks, seed, DELTA, EPS, leaf_always_child=True)
    rows = []

    def add(policy, rho, m, fixed_point="", gamma=""):
        rows.append({"seed": seed, "rho": rho, "policy": policy, "gamma": gamma,
                     "fixed_point": fixed_point, **asdict(m)})

    for rho in RHOS:
        z = rho * _p_bar
        kw = dict(zeta=z, p_bar=_p_bar)
        hz = dict(kw, gamma=GAMMA, ttl=2 * (z + _p_bar))
        add("reactive", rho, simulate(tasks, **kw))
        m, ok = simulate_clairvoyant_eviction(tasks, **kw)
        add("clairvoyant", rho, m, ok)
        add("horizon", rho, simulate(tasks, predictions=paper, **hz), gamma=GAMMA)
        add("horizon_fitted", rho, simulate(tasks, predictions=fitted, **hz), gamma=GAMMA)
        add("reactive_eft", rho, simulate(tasks, placement="eft", **kw))
        add("horizon_eft", rho, simulate(tasks, placement="eft", predictions=paper, **hz), gamma=GAMMA)
        add("horizon_eft_fitted", rho, simulate(tasks, placement="eft", predictions=fitted, **hz), gamma=GAMMA)
        add("no_setup", rho, simulate(tasks, zeta=0.0, p_bar=_p_bar))
        if rho in SWEEP_RHO:
            for g in SWEEP_GAMMA:
                add("sweep_gamma", rho, simulate(tasks, predictions=sweep, **{**hz, "gamma": g}), gamma=g)
            for f in (0.5, 2.0):
                add(f"ttl_x{f:g}", rho, simulate(tasks, predictions=paper, **{**hz, "ttl": f * hz["ttl"]}), gamma=GAMMA)
            add("reclaim", rho, simulate(tasks, predictions=paper, reclaim=True, **hz), gamma=GAMMA)
            add("published_leaf_rule", rho, simulate(tasks, predictions=leafy, **hz), gamma=GAMMA)
    return rows


def main() -> None:
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "src/mitosis/sim", "src/mitosis/model",
                            str(OUT / "run.py")], capture_output=True, text=True, cwd=ROOT).stdout
    if dirty:
        raise SystemExit("commit the simulator and this script first:\n" + dirty)
    with ProcessPoolExecutor(4) as ex:
        ex_rows = list(ex.map(expansions, FIT_SEEDS, chunksize=25))
    fit = [e for r in ex_rows[:800] for e in r]
    cal = [e for r in ex_rows[800:] for e in r]
    oracle = ConformalExpansionOracle(target_delta=DELTA).fit(fit)
    oracle.calibrate(cal)
    p_bar = mean_service()
    with ProcessPoolExecutor(4, initializer=init, initargs=(oracle, p_bar)) as ex:
        rows = [r for rs in ex.map(one_seed, SEEDS, chunksize=5) for r in rs]
    with gzip.open(OUT / "raw_results.csv.gz", "wt", newline="") as f:
        wr = csv.DictWriter(f, rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    write_manifest(OUT, experiment="e13_corrected_headline", params={
        "seeds": [0, 199], "rhos": RHOS, "p_bar": p_bar, "gamma": GAMMA, "delta": DELTA, "epsilon": EPS,
        "fit_seeds": [10_000, 10_999], "n_nodes": 3, "residency": 2, "slots": 2, "ttl": "2*(zeta+p_bar)"},
        extra={"note": "simulator sources committed; other uncommitted files in the tree equal release artifact-v2.0"})
    print(len(rows), "runs; p_bar", p_bar)


if __name__ == "__main__":
    main()
