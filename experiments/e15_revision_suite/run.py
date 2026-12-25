#!/usr/bin/env python3
"""Simulation suite of the revision (protocol B5). Every run is written.

Usage: run.py PART [WORKERS]   with PART one of
  main rho_sweep chains cost gamma_delta scale recorded optimum confirm scarcity regime recorded_b6 workflows
"""
from __future__ import annotations

import csv
import glob
import gzip
import itertools
import os
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "experiments/e13_corrected_headline")]

import numpy as np

import run as e13
from analysis.manifest import write_manifest
from mitosis.eo.conformal import ConformalExpansionOracle
from mitosis.eo.corpus import ExpansionExample, load_expansions
from mitosis.model.types import Role
from mitosis.sim.residency_engine import NO_MODEL, Simulator, Task, simulate, simulate_clairvoyant_eviction, tasks_from_sampled
from mitosis.sim.workload import sample_workflow

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ["SMOKE_OUT"]) if "--smoke" in sys.argv else HERE
PUBLIC = ROOT.parents[1] / "MITOSIS-HORIZON/data/traces"      # the published copy beside a development checkout, if there is one
TRACES = os.environ.get("MITOSIS_TRACES", str(PUBLIC if PUBLIC.exists() else ROOT / "data/traces"))
SMOKE = "--smoke" in sys.argv                  # seeds outside the study, nothing saved in place
SEEDS = range(19_100, 19_106) if SMOKE else range(21_000, 21_400) if {"confirm", "scarcity", "regime", "workflows"} & set(sys.argv) else range(20_000, 20_400)
RHO6, RHO3, RHO2 = (0.25, 0.5, 1.13, 2.0, 4.0, 9.69), (0.25, 1.13, 9.69), (1.13, 9.69)
RHO13 = tuple(float(f"{x:.3g}") for x in np.geomspace(0.1, 10, 13))
LAMBDAS = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0)
GAMMA, DELTA = 0.5, 0.1
P_BAR = e13.mean_service()
ROLE_MODEL = {"planner": "large", "aggregator": "large", "worker": "medium", "verifier": "small", "tool": NO_MODEL}
ENUM_MODEL = {Role.PLANNER: "large", Role.REDUCER: "large", Role.CODER: "medium", Role.VERIFIER: "small"}


# -- what is learned from training workflows ----------------------------------

class Learned:
    """Oracle, service times and class shares. Built from training workflows only."""

    def __init__(self, train, cal, services, delta=DELTA, relabel=None):
        self.oracle = ConformalExpansionOracle(target_delta=delta).fit(train)
        self.oracle.calibrate(cal)
        self.labels = relabel                     # None, "as_recorded" or "role_map"
        self.services = {k: np.array(v) for k, v in services.items()}
        self.all_services = np.concatenate(list(self.services.values()))
        n, self.trans = Counter(), defaultdict(Counter)
        for x in train:
            kids = {self.relabel(r, m) for r, m in zip(x.child_roles, x.child_model_classes)} - {NO_MODEL}
            here = (x.role, self.relabel(x.role, x.model_class))
            self.trans[here]["steps"] += 1
            self.trans[here].update(kids)
            n[here[1]] += 1
        n.pop(NO_MODEL, None)
        self.share = {m: c / sum(n.values()) for m, c in n.items()}

    def relabel(self, role, m):
        """The class a task of this role loads, under the labelling in use."""
        if self.labels is None:
            return m
        if role == Role.TOOL_CALL:
            return NO_MODEL
        return ENUM_MODEL[role] if self.labels == "role_map" else m

    def fragments(self, ctx):
        return self.oracle.predict_set(*ctx)

    def classes(self, fragment):
        return [c for c in (self.relabel(r, m) for r, m in fragment) if c != NO_MODEL]

    def top(self, ctx):
        frag = [(Role(r), m) for r, m in self.fragments(ctx)[0][0]]
        return tuple(self.classes(frag)), tuple(itertools.chain.from_iterable(
            self.classes([(Role(r), m) for r, m in self.fragments((cr, cm, ctx[2] + 1))[0][0]]) for cr, cm in frag))

    def q(self, ctx):
        """q_m: total probability of the fragments in the set that contain m, not renormalised."""
        q = Counter()
        for frag, p in self.fragments(ctx):
            for m in set(self.classes([(Role(r), c) for r, c in frag])):
                q[m] += p
        return tuple(sorted(((m, float(p)) for m, p in q.items()), key=lambda x: (-x[1], x[0])))

    def marginal(self, role, m):
        """Training share of expansions of this (role, class) with at least one child of each class."""
        c = self.trans.get((role, m))
        return () if not c else tuple(sorted(((x, c[x] / c["steps"]) for x in self.share if c[x]), key=lambda a: (-a[1], a[0])))

    def warm(self):
        return tuple(sorted(self.share, key=lambda m: (-self.share[m], m)))

    def specbox(self, role, m, threshold=0.6):
        c = self.trans.get((role, m), Counter())
        k = max(1, len(self.share))
        p = {x: (c[x] + 1) / (c["steps"] + k) for x in self.share}
        best = min(p, key=lambda x: (-p[x], x))
        return (best,) if p[best] >= threshold else ()

    def hidden(self, role, m, zeta, scale):
        """Mean of min(zeta, A) over training services of this role and class."""
        s = self.services.get((role, m))
        s = self.all_services if s is None or len(s) < 5 else s
        return float(np.minimum(zeta, s * scale).mean())


def dedupe(seq):
    return tuple(dict.fromkeys(seq))


def predictions(L: Learned, ctx: dict[int, tuple]):
    """Everything the online policies are told, per node."""
    top, far, q, spec = {}, {}, {}, {}
    for n, c in ctx.items():
        top[n], f = L.top(c)
        far[n] = dedupe(f)
        q[n] = L.q(c)
        spec[n] = L.specbox(c[0], L.relabel(c[0], c[1]))
    return top, far, q, spec


def policies(T, z, pb, pred, L, n_nodes=3):
    """The policy set of X1 and X6."""
    top, far, _, spec = pred
    kw = dict(zeta=z, p_bar=pb, n_nodes=n_nodes)
    hz = dict(gamma=GAMMA, ttl=2 * (z + pb))
    kids = {i: tuple(T[c].model_class for c in t.children if T[c].model_class != NO_MODEL) for i, t in T.items()}
    grand = {i: dedupe(m for c in t.children for m in kids[c]) for i, t in T.items()}
    yield "reactive", simulate(T, **kw)
    yield "clairvoyant", simulate_clairvoyant_eviction(T, **kw)[0]
    yield "horizon", simulate(T, predictions=top, **kw, **hz)
    e = dict(kw, placement="eft")
    yield "reactive_eft", simulate(T, **e)
    yield "clairvoyant_eft", simulate_clairvoyant_eviction(T, **e)[0]
    yield "horizon_eft", simulate(T, predictions=top, **e, **hz)
    yield "horizon_eft_perfect", simulate(T, predictions=kids, **e, **hz)
    yield "chained_eft", simulate(T, predictions=top, far=far, **e, **hz)
    yield "awto_style", simulate(T, **{**e, "placement": "batch"}, class_share=L.share)
    yield "specbox_style", simulate(T, predictions=spec, **e, **{**hz, "gamma": 1.0})
    yield "declared", simulate(T, predictions=kids, **e, **{**hz, "gamma": 1.0})
    yield "declared_chained", simulate(T, predictions=kids, far=grand, **e, **{**hz, "gamma": 1.0})
    yield "no_setup", simulate(T, **{**e, "zeta": 0.0})


def cost_test(lam, zeta, ttl, q_window, share):
    """Eq. (8). q_window[v] is the expected hidden setup, E[min(zeta, |A_v|)]."""
    def admit(sim, v, m, q, n, victim):
        node = sim.nodes[n]
        mu = sum(c.pins > 0 for c in node.copies.values()) / sim.R
        displaced = share.get(victim, 0.0) * zeta if victim is not None else 0.0
        return q * q_window[v] > lam * ((1 - q) * zeta + mu * ttl + displaced)
    return admit


# -- generated workflows --------------------------------------------------------

L = None


def init(learned):
    global L
    L = learned


def generated(seed):
    w = sample_workflow(e13.KERNEL, f"s{seed}", seed)
    d = e13.depths(w)
    lab = {n: w.pwg.label(n) for n in w.pwg.g.nodes}
    return tasks_from_sampled(w), {n: (lab[n].role, lab[n].model_class, d[n]) for n in lab}


def row(key, m, **extra):
    return {**key, **extra, **asdict(m), "W": m.speculation_cost_s}


def main_seed(seed):
    T, ctx = generated(seed)
    pred, out = predictions(L, ctx), []
    for rho in RHO6:
        out += [row({"wf": seed, "rho": rho, "policy": p}, m) for p, m in policies(T, rho * P_BAR, P_BAR, pred, L)]
    return out


def rho_seed(seed):
    T, ctx = generated(seed)
    top, out = predictions(L, ctx)[0], []
    flat = {i: replace(t, service_s=P_BAR if t.model_class != NO_MODEL else t.service_s) for i, t in T.items()}
    for service, TT in (("generator", T), ("constant", flat)):
        kids = {i: tuple(T[c].model_class for c in t.children if T[c].model_class != NO_MODEL) for i, t in T.items()}
        for rho in RHO13:
            z = rho * P_BAR
            for pl in ("round_robin", "eft"):
                kw = dict(zeta=z, p_bar=P_BAR, placement=pl)
                hz = dict(gamma=GAMMA, ttl=2 * (z + P_BAR))
                k = {"wf": seed, "rho": rho, "service": service, "placement": pl}
                out += [row(k, simulate(TT, **kw), policy="reactive"),
                        row(k, simulate(TT, predictions=top, **kw, **hz), policy="horizon"),
                        row(k, simulate(TT, predictions=kids, **kw, **hz), policy="horizon_perfect")]
    return out


def chain_seed(seed):
    rng, out = np.random.default_rng(seed), []
    pool = L.all_services
    seq = [int(rng.integers(3))]
    for _ in range(11):
        seq.append(int(rng.choice([c for c in range(3) if c != seq[-1]])) if rng.random() < 0.65 else seq[-1])
    for service in ("generator", "constant"):
        s = rng.choice(pool, 12) if service == "generator" else np.full(12, P_BAR)
        T = {i: Task(i, i - 1 if i else None, f"model-{c}", float(s[i]), (i + 1,) if i < 11 else ()) for i, c in enumerate(seq)}
        pred = {i: (f"model-{seq[i + 1]}",) if i < 11 else () for i in T}
        for rho in RHO13:
            z = rho * P_BAR
            kw = dict(zeta=z, p_bar=P_BAR, n_nodes=1, residency=2, slots=1, placement="eft")
            k = {"wf": seed, "rho": rho, "service": service}
            out += [row(k, simulate(T, **kw), policy="reactive"),
                    row(k, simulate(T, predictions=pred, gamma=0.5, ttl=2 * (z + P_BAR) + 1e6, **kw), policy="horizon")]
    return out


def cost_seed(seed):
    T, ctx = generated(seed)
    _, _, q, _ = predictions(L, ctx)
    out = []
    for rho in RHO3:
        z = rho * P_BAR
        ttl = 2 * (z + P_BAR)
        kw = dict(zeta=z, p_bar=P_BAR, placement="eft")
        glob_ = float(min(z, P_BAR))
        win = {"known": {i: min(z, t.service_s) for i, t in T.items()},
               "estimated": {i: L.hidden(ctx[i][0], ctx[i][1], z, 1.0) for i in T},
               "unknown": {i: glob_ for i in T}}
        k = {"wf": seed, "rho": rho}
        out.append(row(k, simulate(T, **kw), policy="reactive", window="", lam=""))
        out.append(row(k, simulate(T, predictions=predictions(L, ctx)[0], gamma=GAMMA, ttl=ttl, **kw), policy="horizon", window="", lam=""))
        for name, w in win.items():
            for lam in LAMBDAS:
                m = simulate(T, predictions=q, gamma=1.0, ttl=ttl, admit=cost_test(lam, z, ttl, w, L.share), **kw)
                out.append(row(k, m, policy="cost_test", window=name, lam=lam))
    return out


ORACLES = None


def init_many(learned):
    global ORACLES, L
    ORACLES, L = learned, learned[DELTA]


def sweep_seed(seed):
    T, ctx = generated(seed)
    top, out = predictions(L, ctx)[0], []
    for rho, pl in itertools.product(RHO2, ("round_robin", "eft")):
        z = rho * P_BAR
        ttl, kw = 2 * (z + P_BAR), dict(zeta=z, p_bar=P_BAR, placement=pl)

        def add(factor, level, **o):
            m = simulate(T, **{**kw, "predictions": top, "gamma": GAMMA, "ttl": ttl, **o})
            out.append(row({"wf": seed, "rho": rho, "placement": pl, "factor": factor, "level": level}, m))
        for k in range(7):
            add("gamma_slots", k, gamma=k / 6)
        for d in (0.0, .05, .1, .2, .4):
            add("injected_delta", d, predictions=e13.injected(T, seed, d, e13.EPS))
            qs = {n: tuple(m for m, _ in ORACLES[d].q(c)) for n, c in ctx.items()}
            add("set_target_delta", d, predictions=qs)
        for f in (.25, .5, 1., 2., 4.):
            add("ttl_factor", f, ttl=f * ttl)
    return out


def scale_seed(seed):
    T, ctx = generated(seed)
    top, out = predictions(L, ctx)[0], []
    for rho, n, pl in itertools.product(RHO2, (1, 2, 3, 6, 12, 24), ("round_robin", "eft")):
        z = rho * P_BAR
        kw = dict(zeta=z, p_bar=P_BAR, placement=pl, n_nodes=n)
        k = {"wf": seed, "rho": rho, "nodes": n, "placement": pl}
        out += [row(k, simulate(T, **kw), policy="reactive"),
                row(k, simulate(T, predictions=top, gamma=GAMMA, ttl=2 * (z + P_BAR), **kw), policy="horizon")]
    return out


def six(T, ctx, learned, z, n_nodes=3):
    """The policy set of protocol B6."""
    top, _, q, _ = predictions(learned, ctx)
    marg = {i: learned.marginal(c[0], learned.relabel(c[0], c[1])) for i, c in ctx.items()}
    ttl = 2 * (z + P_BAR)
    kw = dict(zeta=z, p_bar=P_BAR, placement="eft", n_nodes=n_nodes)
    test = cost_test(0.01, z, ttl, {i: min(z, P_BAR) for i in T}, learned.share)
    kids = {i: tuple(T[c].model_class for c in t.children if T[c].model_class != NO_MODEL) for i, t in T.items()}
    grand = {i: dedupe(m for c in t.children for m in kids[c]) for i, t in T.items()}
    yield "reactive", simulate(T, **kw)
    yield "warm_pool", simulate(T, warm=learned.warm(), **kw)
    yield "top", simulate(T, predictions=top, gamma=GAMMA, ttl=ttl, **kw)
    yield "cost_oracle", simulate(T, predictions=q, gamma=1.0, ttl=ttl, admit=test, **kw)
    yield "cost_marginal", simulate(T, predictions=marg, gamma=1.0, ttl=ttl, admit=test, **kw)
    yield "declared", simulate(T, predictions=kids, gamma=1.0, ttl=ttl, **kw)
    yield "declared2", simulate(T, predictions=kids, far=grand, gamma=1.0, ttl=ttl, **kw)


def confirm_seed(seed):
    T, ctx = generated(seed)
    return [row({"wf": seed, "rho": rho, "policy": p}, m) for rho in RHO3 for p, m in six(T, ctx, L, rho * P_BAR)]


def redraw(seed, k, eta):
    """Same tree, new classes: the child's class follows the parent's with probability 1 - eta."""
    T, ctx = generated(seed)
    rng, cls = np.random.default_rng([seed, k, round(100 * eta)]), {}
    for i in sorted(T):
        p = T[i].parent
        cls[i] = int(rng.integers(k)) if p is None or rng.random() < eta else (cls[p] + 1) % k
    name = {i: f"c{c:02d}" for i, c in cls.items()}
    return ({i: replace(t, model_class=name[i]) for i, t in T.items()},
            {i: (c[0], name[i], c[2]) for i, c in ctx.items()})


def examples(a):
    seed, k, eta = a
    T, ctx = redraw(seed, k, eta)
    return [ExpansionExample(f"fit-{seed}", i, c[0], c[1], c[2], 0, 0, tuple(ctx[x][0] for x in T[i].children),
                             tuple(ctx[x][1] for x in T[i].children)) for i, c in ctx.items()]


def scarcity_cell(a):
    k, eta = a
    ex = [examples((s, k, eta)) for s in range(10_000, 10_020 if SMOKE else 11_000)]
    cut = int(.8 * len(ex))
    learned = Learned([e for r in ex[:cut] for e in r], [e for r in ex[cut:] for e in r], {("", ""): [1.0]})
    out = []
    for seed in SEEDS[:200]:
        T, ctx = redraw(seed, k, eta)
        for rho in RHO2:
            out += [row({"wf": seed, "classes": k, "eta": eta, "rho": rho, "policy": p}, m) for p, m in six(T, ctx, learned, rho * P_BAR)]
    return out


def hybrids(T, ctx, learned, z, n_nodes=3):
    marg = {i: learned.marginal(c[0], learned.relabel(c[0], c[1])) for i, c in ctx.items()}
    ttl = 2 * (z + P_BAR)
    kw = dict(zeta=z, p_bar=P_BAR, placement="eft", n_nodes=n_nodes, warm=learned.warm(), gamma=1.0, ttl=ttl)
    kids = {i: tuple(T[c].model_class for c in t.children if T[c].model_class != NO_MODEL) for i, t in T.items()}
    grand = {i: dedupe(m for c in t.children for m in kids[c]) for i, t in T.items()}
    yield "warm_cost", simulate(T, predictions=marg, admit=cost_test(0.01, z, ttl, {i: min(z, P_BAR) for i in T}, learned.share), **kw)
    yield "warm_declared2", simulate(T, predictions=kids, far=grand, **kw)


def regime_cell(a):
    k, eta = a
    ex = [examples((s, k, eta)) for s in range(10_000, 10_020 if SMOKE else 11_000)]
    cut = int(.8 * len(ex))
    learned = Learned([e for r in ex[:cut] for e in r], [e for r in ex[cut:] for e in r], {("", ""): [1.0]})
    out = []
    for seed in SEEDS[:100]:
        T, ctx = redraw(seed, k, eta)
        for rho in RHO6:
            for p, m in itertools.chain(six(T, ctx, learned, rho * P_BAR), hybrids(T, ctx, learned, rho * P_BAR)):
                out.append({"wf": seed, "classes": k, "eta": eta, "rho": rho, "policy": p, "n_tasks": m.n_tasks, "makespan": m.makespan, "W": m.speculation_cost_s})
    return out


def scaled_to(T, pb):
    """Recorded workflows are brought to the common mean service time; rho is unchanged by this."""
    return {i: replace(t, service_s=t.service_s * P_BAR / pb) for i, t in T.items()}


def recorded_b6(a):
    (rid, rs, pb), labels, learned, ctx = a
    T = scaled_to(recorded_tasks(rs, labels), pb)
    return [{"wf": rid, "labels": labels, "rho": rho, "policy": p, "n_tasks": m.n_tasks, "makespan": m.makespan, "W": m.speculation_cost_s,
             "cold_loads": m.cold_loads, "n_spec_loads": m.n_spec_loads}
            for rho in RHO6 for p, m in itertools.chain(six(T, ctx, learned, rho * P_BAR), hybrids(T, ctx, learned, rho * P_BAR))]


def structure(T):
    depth, level = {}, Counter()
    for i in sorted(T, key=lambda i: -1 if T[i].parent is None else i):
        d, x = 0, T[i]
        while x.parent is not None:
            d, x = d + 1, T[x.parent]
        depth[i] = d
        level[d] += 1
    return {"tasks": len(T), "depth": max(depth.values()) + 1, "width": max(level.values()), "fanout": max(len(t.children) for t in T.values())}


def critical(sim):
    i = max(sim.finish, key=lambda k: (sim.finish[k], k))
    cold = setup = n = 0
    while i is not None:
        x = sim.trace[i]
        cold, setup, n, i = cold + x["cold"], setup + x["start"] - x["ready"], n + 1, sim.tasks[i].parent
    return cold, setup, n


def per_workflow(kind, wid, T, ctx, learned):
    out = []
    marg, st = {i: learned.marginal(c[0], learned.relabel(c[0], c[1])) for i, c in ctx.items()}, structure(T)
    top = {i: learned.top(c)[0] for i, c in ctx.items()}
    kids = {i: tuple(T[c].model_class for c in t.children if T[c].model_class != NO_MODEL) for i, t in T.items()}
    grand = {i: dedupe(m for c in t.children for m in kids[c]) for i, t in T.items()}
    for rho in RHO2:
        z = rho * P_BAR
        ttl, kw = 2 * (z + P_BAR), dict(zeta=z, p_bar=P_BAR)
        e = dict(kw, placement="eft")
        test = cost_test(0.01, z, ttl, {i: min(z, P_BAR) for i in T}, learned.share)
        for name, k in {"round_robin": kw, "horizon_round_robin": dict(kw, predictions=top, gamma=GAMMA, ttl=ttl), "reactive": e,
                        "warm_pool": dict(e, warm=learned.warm()), "top": dict(e, predictions=top, gamma=GAMMA, ttl=ttl),
                        "cost": dict(e, predictions=marg, gamma=1.0, ttl=ttl, admit=test),
                        "declared2": dict(e, predictions=kids, far=grand, gamma=1.0, ttl=ttl)}.items():
            sim = Simulator(T, n_nodes=3, **k)
            m = sim.run()
            cold, setup, n = critical(sim)
            out.append({"kind": kind, "wf": wid, **st, "rho": rho, "policy": name, "makespan": m.makespan, "workers": len({x["node"] for x in sim.trace.values()}),
                        "loads": m.cold_loads + m.n_spec_loads, "critical_tasks": n, "critical_cold": cold, "critical_wait_s": setup})
    return out


def workflow_generated(seed):
    T, ctx = generated(seed)
    return per_workflow("generated", seed, T, ctx, L)


def workflow_recorded(a):
    (rid, rs, pb), labels, learned, ctx = a
    if labels != "role_map":
        return []
    return per_workflow("recorded", rid, scaled_to(recorded_tasks(rs, labels), pb), ctx, learned)


# -- recorded workflows -----------------------------------------------------------

def load_recorded():
    dbs = [f for f in sorted(glob.glob(TRACES + "/**/m0_real.db", recursive=True)) if "pipeline-check" not in f]
    if not dbs:
        raise SystemExit(f"no traces under {TRACES}")
    ex, wfs = load_expansions(dbs), []
    for f in dbs:
        by = defaultdict(list)
        for r in sqlite3.connect("file:" + f.replace("\\", "/") + "?mode=ro", uri=True).execute(
                "select run_id,node_id,parent_id,role,model_class,wall_start,wall_end from stf_records order by run_id,node_id"):
            by[r[0]].append(r)
        calls = [r[6] - r[5] for rs in by.values() for r in rs if r[3] != "tool"]
        wfs += [(rid, rs, float(np.mean(calls))) for rid, rs in sorted(by.items())]
    return ex, wfs


def recorded_tasks(rs, labels):
    kids = defaultdict(list)
    for r in rs:
        kids[r[2]].append(r[1])
    return {r[1]: Task(r[1], r[2], ROLE_MODEL[r[3]] if labels == "role_map" else (NO_MODEL if r[3] == "tool" else r[4]),
                    max(r[6] - r[5], .05), tuple(sorted(kids.get(r[1], ())))) for r in rs}


def recorded_one(a):
    (rid, rs, pb), labels, learned, ctx = a
    T, pred = recorded_tasks(rs, labels), predictions(learned, ctx)
    return [row({"wf": rid, "labels": labels, "rho": rho, "policy": p, "p_bar": pb}, m)
            for rho in RHO6 for p, m in policies(T, rho * pb, pb, pred, learned)]


def recorded_jobs():
    ex, wfs = load_recorded()
    ids = sorted({x.run_id for x in ex})
    np.random.default_rng(0).shuffle(ids)
    half = set(ids[:len(ids) // 2])
    ctx = defaultdict(dict)
    for x in ex:
        ctx[x.run_id][x.node_id] = (x.role, x.model_class, x.depth)

    jobs = []
    for labels in ("role_map", "as_recorded"):
        for part, train in ((half, set(ids) - half), (set(ids) - half, half)):
            s = sorted(train)
            k = int(.67 * len(s))
            a, b = set(s[:k]), set(s[k:])
            learned = Learned([x for x in ex if x.run_id in a], [x for x in ex if x.run_id in b], {("", ""): [1.0]}, relabel=labels)
            jobs += [(w, labels, learned, dict(ctx[w[0]])) for w in wfs if w[0] in part]
    return jobs


# -- exact optimum on small instances ------------------------------------------------

def optimum(T, z, ahead, n_nodes=2):
    """Exact makespan with one residency and one execution slot per node.

    `ahead`: the next model may start loading as soon as the node is free, even
    before the task is ready. Otherwise loading waits for the task. Depth-first
    search over which ready task goes next to which node, with a bound.
    """
    tail = {}

    def path(i):
        if i not in tail:
            tail[i] = T[i].service_s + max((path(c) for c in T[i].children), default=0.0)
        return tail[i]
    for i in T:
        path(i)
    best = [float("inf")]

    def go(ready, nodes, done):
        if max([done] + [r + tail[i] for i, r in ready.items()]) >= best[0] - 1e-9:
            return
        if not ready:
            best[0] = done
            return
        for i in sorted(ready, key=lambda i: -tail[i]):
            for n in sorted(set(nodes), key=lambda x: x[0]):
                free, m = n
                k = T[i].model_class
                load = 0.0 if k in (NO_MODEL, m) else z
                start = max(ready[i], free + load) if ahead else max(ready[i], free) + load
                fin = start + T[i].service_s
                nd = list(nodes)
                nd.remove(n)
                nd.append((fin, m if k == NO_MODEL else k))
                go({**{a: b for a, b in ready.items() if a != i}, **{c: fin for c in T[i].children}},
                   tuple(sorted(nd, key=str)), max(done, fin))
    go({i: 0.0 for i, t in T.items() if t.parent is None}, tuple((0.0, "") for _ in range(n_nodes)), 0.0)
    return best[0]


def optimum_seed(seed):
    T, ctx = generated(seed)
    if not 5 <= len(T) <= 8:
        return []
    top, out = predictions(L, ctx)[0], []
    kids = {i: tuple(T[c].model_class for c in t.children) for i, t in T.items()}
    for rho in RHO3:
        z = rho * P_BAR
        kw = dict(zeta=z, p_bar=P_BAR, n_nodes=2, residency=1, slots=1, placement="eft")
        hz = dict(gamma=1.0, ttl=2 * (z + P_BAR))
        k = {"wf": seed, "rho": rho, "n_tasks": len(T)}
        vals = {"optimum_ahead": optimum(T, z, True), "optimum_reactive": optimum(T, z, False),
                "reactive_eft": simulate(T, **kw).makespan, "horizon_eft": simulate(T, predictions=top, **kw, **hz).makespan,
                "horizon_eft_perfect": simulate(T, predictions=kids, **kw, **hz).makespan,
                "awto_style": simulate(T, **{**kw, "placement": "batch"}, class_share=L.share).makespan,
                "clairvoyant_eft": simulate_clairvoyant_eviction(T, **kw)[0].makespan}
        out += [{**k, "policy": p, "makespan": v} for p, v in vals.items()]
    return out


# -- driver -------------------------------------------------------------------------------

def train_generated(ex):
    rows = list(ex.map(e13.expansions, e13.FIT_SEEDS, chunksize=25))
    fit = [e for r in rows[:800] for e in r]
    cal = [e for r in rows[800:] for e in r]
    services = defaultdict(list)
    for s in range(10_000, 10_400):
        T, ctx = generated(s)
        for i, t in T.items():
            services[ctx[i][:2]].append(t.service_s)
    return fit, cal, services


def write(name, rows):
    with gzip.open(OUT / f"{name}.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(name, len(rows), "rows")


def main():
    part, workers = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "src/mitosis/sim/residency_engine.py", str(HERE / "run.py")],
                           capture_output=True, text=True, cwd=ROOT).stdout
    if dirty and not SMOKE:
        raise SystemExit("commit the simulator and this script first:\n" + dirty)
    if part == "scarcity":
        with ProcessPoolExecutor(workers) as ex:
            rows = [r for rs in ex.map(scarcity_cell, itertools.product((3, 6, 12), (0.0, .35, 1.0))) for r in rs]
    elif part == "regime":
        with ProcessPoolExecutor(workers) as ex:
            rows = [r for rs in ex.map(regime_cell, itertools.product((24, 12, 8, 6, 4, 3), (0.0, .35))) for r in rs]
    elif part in ("recorded_b6", "workflows"):
        jobs = recorded_jobs()[::40 if SMOKE else 1]
        with ProcessPoolExecutor(workers) as ex:
            rows = [r for rs in ex.map(recorded_b6 if part == "recorded_b6" else workflow_recorded, jobs, chunksize=8) for r in rs]
        if part == "workflows":
            with ProcessPoolExecutor(workers) as ex:
                learned = Learned(*train_generated(ex))
            with ProcessPoolExecutor(workers, initializer=init, initargs=(learned,)) as ex:
                rows += [r for rs in ex.map(workflow_generated, SEEDS, chunksize=5) for r in rs]
    elif part == "recorded":
        with ProcessPoolExecutor(workers) as ex:
            rows = [r for rs in ex.map(recorded_one, recorded_jobs()[::40 if SMOKE else 1], chunksize=8) for r in rs]
    else:
        fn, seeds = {"main": (main_seed, SEEDS), "rho_sweep": (rho_seed, SEEDS), "chains": (chain_seed, SEEDS[:200]),
                     "cost": (cost_seed, SEEDS), "gamma_delta": (sweep_seed, SEEDS), "scale": (scale_seed, SEEDS),
                     "optimum": (optimum_seed, SEEDS), "confirm": (confirm_seed, SEEDS)}[part]
        with ProcessPoolExecutor(workers) as ex:
            fit, cal, services = train_generated(ex)
        if part == "gamma_delta":
            arg, start = {d: Learned(fit, cal, services, delta=d) for d in (0.0, .05, .1, .2, .4)}, init_many
        else:
            arg, start = Learned(fit, cal, services), init
        with ProcessPoolExecutor(workers, initializer=start, initargs=(arg,)) as ex:
            rows = [r for rs in ex.map(fn, seeds, chunksize=5) for r in rs]
    write(part, rows)
    write_manifest(OUT, experiment="e15_revision_suite", filename=f"manifest_{part}.json", params={
        "part": part, "seeds": [SEEDS[0], SEEDS[-1]], "p_bar": P_BAR, "gamma": GAMMA, "delta": DELTA, "rows": len(rows)})


if __name__ == "__main__":
    main()
