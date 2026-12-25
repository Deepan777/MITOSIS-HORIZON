#!/usr/bin/env python3
"""Choose the live workflows and freeze the oracle's predictions for them.

Selection is by rule and seed only; no policy is simulated here.
  recorded:  graphs from the public traces, 8 to 30 model calls, at least one
             node with two or more model-calling children. The originals hardly
             switch models, so a fixed role-to-model map is applied (disclosed).
  generated: the synthetic generator at fresh seeds from 20000, 8 to 30 tasks.
Usage: make_workloads.py <directory with m0_real.db files>
"""
import glob
import importlib.util
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "experiments/e13_corrected_headline")]
import numpy as np

import run as e13
from mitosis.eo.conformal import ConformalExpansionOracle
from mitosis.eo.corpus import load_expansions
from mitosis.model.types import Role
from mitosis.sim.residency_engine import tasks_from_sampled
from mitosis.sim.workload import sample_workflow

sys.argv, _argv = sys.argv[:1], sys.argv
_spec = importlib.util.spec_from_file_location("suite", ROOT / "experiments/e15_revision_suite/run.py")
suite = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(suite)               # Learned, redraw, examples
sys.argv = _argv

SEED, N_EACH, LO, HI = 20_000, 12, 8, 30
ROLE_MODEL = {"planner": "qwen1.5b", "aggregator": "qwen1.5b", "worker": "qwen0.5b", "verifier": "smol360m", "tool": "none"}
ENUM_MODEL = {Role.PLANNER: "qwen1.5b", Role.REDUCER: "qwen1.5b", Role.CODER: "qwen0.5b", Role.VERIFIER: "smol360m"}
SIZE = {"large": "qwen1.5b", "medium": "qwen0.5b", "small": "smol360m"}
GEN_MODEL = {"none": "none", "model-0": "smol360m", "model-1": "qwen0.5b", "model-2": "qwen1.5b"}


def recorded(trace_dir):
    dbs = [f for f in sorted(glob.glob(trace_dir + "/**/m0_real.db", recursive=True)) if "pipeline-check" not in f]
    ex = load_expansions(dbs)
    ids = sorted({x.run_id for x in ex})
    np.random.default_rng(0).shuffle(ids)
    first = set(ids[:len(ids) // 2])

    def fit(s):                                   # cross-fitting: never predict a run the oracle has seen
        s = sorted(s)
        k = int(.67 * len(s))
        a, b = set(s[:k]), set(s[k:])
        o = ConformalExpansionOracle(target_delta=.1).fit([x for x in ex if x.run_id in a])
        o.calibrate([x for x in ex if x.run_id in b])
        return o
    for_first, for_rest = fit(set(ids) - first), fit(first)
    ctx = {(x.run_id, x.node_id): x for x in ex}
    pool = []
    for f in dbs:
        by = {}
        for r in sqlite3.connect("file:" + f.replace("\\", "/") + "?mode=ro", uri=True).execute(
                "select run_id,node_id,parent_id,role,wall_start,wall_end from stf_records order by run_id,node_id"):
            by.setdefault(r[0], []).append(r)
        for rid, rows in by.items():
            tasks = [{"id": n, "p": p, "m": ROLE_MODEL[role], "s": max(b - a, .05)} for _, n, p, role, a, b in rows]
            fan = Counter(t["p"] for t in tasks if t["m"] != "none" and t["p"] is not None)
            if not (LO <= sum(t["m"] != "none" for t in tasks) <= HI and max(fan.values(), default=0) >= 2):
                continue
            oracle, pred = (for_first if rid in first else for_rest), {}
            for t in tasks:
                x = ctx[rid, t["id"]]
                pred[t["id"]] = [ENUM_MODEL[Role(r)] for r, _ in oracle.predict_set(x.role, x.model_class, x.depth)[0][0]
                                 if Role(r) in ENUM_MODEL]
            pool.append({"kind": "recorded", "source": rid, "tasks": tasks, "pred": pred})
    pool.sort(key=lambda w: w["source"])
    pick = np.random.default_rng(SEED).choice(len(pool), N_EACH, replace=False)
    print("recorded workflows that qualify:", len(pool))
    return [pool[i] for i in sorted(pick)]


def generated(first=SEED, count=N_EACH):
    ex = [e for s in range(10_000, 11_000) for e in [e13.expansions(s)]]
    oracle = ConformalExpansionOracle(target_delta=.1).fit([x for r in ex[:800] for x in r])
    oracle.calibrate([x for r in ex[800:] for x in r])
    out, seed = [], first
    while len(out) < count:
        w = sample_workflow(e13.KERNEL, f"s{seed}", seed)
        T, d = tasks_from_sampled(w), e13.depths(w)
        if LO <= len(T) <= HI and any(len(t.children) >= 2 for t in T.values()):
            pred = {}
            for n in T:
                l = w.pwg.label(n)
                pred[n] = [GEN_MODEL[m] for _, m in oracle.predict_set(l.role, l.model_class, d[n])[0][0]]
            out.append({"kind": "generated", "source": f"seed {seed}", "pred": pred, "tasks": [
                {"id": n, "p": t.parent, "m": GEN_MODEL[t.model_class], "s": t.service_s} for n, t in sorted(T.items())]})
        seed += 1
    print("generator seeds tried:", seed - first)
    return out


def learned_fields(L, ctx, name):
    """What the cost test and the warm pool are told: class marginals, class shares, load order."""
    return {"q": {i: [(name[m], q) for m, q in L.marginal(c[0], c[1])] for i, c in ctx.items()},
            "share": {name[m]: s for m, s in L.share.items()}, "warm": [name[m] for m in L.warm()]}


def add_learned(wfs):
    """Fit the class marginals. Recorded workflows: from the half that does not contain them."""
    suite.TRACES = sys.argv[1]
    for (rid, *_), labels, L, ctx in suite.recorded_jobs():
        for w in wfs:
            if labels == "role_map" and w["source"] == rid:
                w |= learned_fields(L, {i: (c[0], L.relabel(c[0], c[1])) for i, c in ctx.items()}, SIZE)
    ex = [e13.expansions(s) for s in range(10_000, 11_000)]
    L = suite.Learned([x for r in ex[:800] for x in r], [x for r in ex[800:] for x in r], {("", ""): [1.0]})
    for w in wfs:
        if w["kind"] == "generated":
            ctx = suite.generated(int(w["source"].split()[1]))[1]
            w |= learned_fields(L, ctx, GEN_MODEL)


def scarce(wfs, k=12):
    """The generated trees again with 12 classes, more than the 6 slots, each class following its parent's."""
    ex = [suite.examples((s, k, 0.0)) for s in range(10_000, 11_000)]
    L = suite.Learned([x for r in ex[:800] for x in r], [x for r in ex[800:] for x in r], {("", ""): [1.0]})
    same, out = {f"c{i:02d}": f"c{i:02d}" for i in range(k)}, []
    for w in wfs:
        if w["kind"] == "generated":
            T, ctx = suite.redraw(int(w["source"].split()[1]), k, 0.0)
            out.append({"kind": "scarce", "source": w["source"], "pred": {i: list(L.top(c)[0]) for i, c in ctx.items()},
                        "tasks": [{"id": n, "p": t.parent, "m": t.model_class, "s": t.service_s} for n, t in sorted(T.items())]}
                       | learned_fields(L, ctx, same))
    return out


if __name__ == "__main__":
    wfs = recorded(sys.argv[1]) + generated()
    add_learned(wfs)
    wfs += scarce(wfs)
    for i, w in enumerate(wfs):
        w["name"] = f"{w['kind'][0].upper()}{i % N_EACH + 1:02d}"
        fan = Counter(t["p"] for t in w["tasks"] if t["p"] is not None)
        print(w["name"], w["source"], "tasks", len(w["tasks"]), "model calls", sum(t["m"] != "none" for t in w["tasks"]),
              "widest fan-out", max(fan.values()), dict(Counter(t["m"] for t in w["tasks"])))
    pilot = generated(19_000, 2)                  # rehearsal only, never reported
    for i, w in enumerate(pilot):
        w["name"] = f"P{i + 1:02d}"
    add_learned(pilot)
    wfs += pilot
    Path(__file__).with_name("workloads.json").write_text(json.dumps(wfs), encoding="utf-8")
