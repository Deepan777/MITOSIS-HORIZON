#!/usr/bin/env python3
"""Simulate the two live families like the recorded corpus (protocol B7): joins kept, cross-fitted halves, policies of B6.
Usage: simulate.py DIR_WITH_families-*.jsonl [OUTDIR] [--shared]     --shared: loads slow each other (protocol B9), files shared_*"""
import csv
import glob
import gzip
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUITE = HERE.parent / "e15_revision_suite"
SHARED = "--shared" in sys.argv
ARGS, sys.argv = [a for a in sys.argv[1:] if a != "--shared"], [str(SUITE / "run.py")]
spec = importlib.util.spec_from_file_location("suite", SUITE / "run.py")
suite = importlib.util.module_from_spec(spec)
sys.modules["suite"] = suite
spec.loader.exec_module(suite)
if SHARED:
    sys.path.insert(0, str(HERE.parent / "e14_live_branching"))
    from shared import Shared
    suite.simulate = lambda T, **kw: Shared(T, **kw).run()
sys.path.insert(0, str(SUITE))
import numpy as np
import summarise as A
from analysis.manifest import write_manifest

SRC, OUT = Path(ARGS[0]), Path(ARGS[1]) if len(ARGS) > 1 else HERE
NM = suite.NO_MODEL
PRE = "shared_" if SHARED else ""


def load():
    recs = [json.loads(x) for f in sorted(glob.glob(str(SRC / "families-*.jsonl"))) for x in open(f, encoding="utf-8")]
    bad = [(r["run_id"], r["error"]) for r in recs if r["error"]]
    print(len(recs), "workflows;", len(bad), "with an error, left out:", bad)
    return [r for r in recs if not r["error"]], bad


def tasks(rows):
    kids = defaultdict(list)
    for r in rows:
        kids[r["parent"]].append(r["node_id"])
    mean = np.mean([r["s"] for r in rows if r["model"] != "none"])
    f = suite.P_BAR / mean
    return {r["node_id"]: suite.Task(r["node_id"], r["parent"], NM if r["model"] == "none" else r["model"], max(r["s"], .05) * f,
                                     tuple(sorted(kids.get(r["node_id"], ()))), tuple(r["after"])) for r in rows}, float(mean)


def contexts(rows):
    by, depth = {r["node_id"]: r for r in rows}, {}
    for r in sorted(rows, key=lambda r: r["node_id"]):
        depth[r["node_id"]] = 0 if r["parent"] is None else depth[r["parent"]] + 1
    return {i: (_role(r["role"]), r["model"], depth[i]) for i, r in by.items()}


def _role(name):
    return {"planner": suite.Role.PLANNER, "aggregator": suite.Role.REDUCER, "worker": suite.Role.CODER, "verifier": suite.Role.VERIFIER, "tool": suite.Role.TOOL_CALL}[name]


def examples(rec):
    c, kids = contexts(rec["rows"]), defaultdict(list)
    for r in rec["rows"]:
        kids[r["parent"]].append(r["node_id"])
    return [suite.ExpansionExample(rec["run_id"], i, x[0], x[1], x[2], 0, 0, tuple(c[k][0] for k in kids.get(i, ())), tuple(c[k][1] for k in kids.get(i, ())))
            for i, x in c.items()]


def entropy(ex):
    """H of the observed fragment given role, as in the paper."""
    by = defaultdict(Counter)
    for e in ex:
        by[e.role.value][tuple(sorted(zip((r.value for r in e.child_roles), e.child_model_classes)))] += 1
    out = {}
    for r, c in by.items():
        p = np.array(list(c.values())) / sum(c.values())
        out[r] = {"n": sum(c.values()), "H_bits": float(max(0, -(p * np.log2(p)).sum())), "mean_children": float(np.mean([len(e.child_roles) for e in ex if e.role.value == r]))}
    return out


def main():
    recs, bad = load()
    out, S = [], {"errors": bad}
    for fam in ("code", "tools"):
        rs = [r for r in recs if r["family"] == fam]
        ids = sorted(r["run_id"] for r in rs)
        np.random.default_rng(0).shuffle(ids)
        half = set(ids[:len(ids) // 2])
        ex = {r["run_id"]: examples(r) for r in rs}
        n = [len(r["rows"]) for r in rs]
        calls = [x["s"] for r in rs for x in r["rows"] if x["model"] != "none"]
        S[fam] = {"workflows": len(rs), "records": sum(n), "tasks_median": float(np.median(n)), "tasks_range": [min(n), max(n)], "service_mean_s": float(np.mean(calls)),
                  "joins_mean_predecessors": float(np.mean([1 + len(x["after"]) for r in rs for x in r["rows"] if x["role"] == "aggregator"])),
                  "entropy": entropy([e for v in ex.values() for e in v]), "miss": [], "model_changes": float(np.mean([
                      by[x["parent"]]["model"] != x["model"] for r in rs for by in [{x["node_id"]: x for x in r["rows"]}] for x in r["rows"] if x["parent"] is not None and x["model"] != "none"]))}
        for part, train in ((half, set(ids) - half), (set(ids) - half, half)):
            s = sorted(train)
            k = int(.67 * len(s))
            L = suite.Learned([e for i in s[:k] for e in ex[i]], [e for i in s[k:] for e in ex[i]], {("", ""): [1.0]})
            for r in rs:
                if r["run_id"] not in part:
                    continue
                T, _ = tasks(r["rows"])
                ctx = contexts(r["rows"])
                for rho in suite.RHO3:
                    out += [suite.row({"family": fam, "wf": r["run_id"], "rho": rho, "policy": p}, m) for p, m in suite.six(T, ctx, L, rho * suite.P_BAR)]
                for e in ex[r["run_id"]]:
                    frag = tuple(sorted(zip((str(getattr(a, "value", a)) for a in e.child_roles), e.child_model_classes)))
                    got = {tuple(sorted((str(getattr(a, "value", a)), m) for a, m in f)) for f, _ in L.fragments((e.role, e.model_class, e.depth))}
                    S[fam]["miss"].append(frag not in got)
        S[fam]["miss"] = float(np.mean(S[fam]["miss"]))
    with gzip.open(OUT / f"{PRE}families.csv.gz", "wt", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    import pandas as pd
    d = pd.DataFrame(out)
    for fam, g in d.groupby("family"):
        for rho, h in g.groupby("rho"):
            w = A.wide(h)
            S[fam][str(rho)] = {p: A.paired(w.reactive, w[p]) for p in ("warm_pool", "cost_marginal", "top", "declared", "declared2")}
            print(fam, rho, {p: A.fmt(v) for p, v in S[fam][str(rho)].items()})
        print(fam, {k: v for k, v in S[fam].items() if k not in map(str, suite.RHO3)})
    (OUT / f"{PRE}summary.json").write_text(json.dumps(S, indent=1))
    if len(ARGS) < 2:
        write_manifest(HERE, experiment="e17_families", filename=f"{PRE}manifest.json", params={"shared_loading": SHARED, "rho": list(suite.RHO3), "policies": "protocol B6", "split": "cross-fitted halves"}, extra={"errors": bad})


if __name__ == "__main__":
    main()
