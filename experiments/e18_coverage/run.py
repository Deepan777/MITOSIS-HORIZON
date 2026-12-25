#!/usr/bin/env python3
"""X11: coverage over 200 workflow-level splits, and reliability of q_m.

Three calibrations of the same scorer:
  expansion  every calibration expansion scores (the paper's construction)
  workflow   one score per workflow, the maximum over its expansions
  one        one expansion drawn at random per calibration workflow, which makes
             the scored units exchangeable with one drawn from a new workflow
Usage: run.py <directory with m0_real.db files>
"""
import importlib.util
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ["MITOSIS_TRACES"] = sys.argv[1]
_argv, sys.argv = sys.argv, sys.argv[:1]
_s = importlib.util.spec_from_file_location("suite", HERE.parent / "e15_revision_suite/run.py")
suite = importlib.util.module_from_spec(_s)
_s.loader.exec_module(suite)
import numpy as np

SPLITS, DELTAS = 200, (0.05, 0.1, 0.2, 0.3)
QBINS = np.linspace(0, 1, 11)


def threshold(scores, delta):
    k = math.ceil((len(scores) + 1) * (1 - delta))
    return float("inf") if k > len(scores) else float(np.sort(scores)[k - 1])


def reliability(pairs):
    q, y = np.array(pairs, float).T
    b = np.clip(np.digitize(q, QBINS) - 1, 0, 9)
    rows = [{"bin": f"{QBINS[i]:.1f}-{QBINS[i + 1]:.1f}", "n": int((b == i).sum()), "q": float(q[b == i].mean()), "observed": float(y[b == i].mean())}
            for i in range(10) if (b == i).any()]
    return {"n": len(q), "calibration_error": float(sum(r["n"] * abs(r["q"] - r["observed"]) for r in rows) / len(q)),
            "brier": float(((q - y) ** 2).mean()), "bins": rows}


def main():
    ex, _ = suite.load_recorded()
    by = defaultdict(list)
    for e in ex:
        by[e.run_id].append(e)
    ids, out, rel = sorted(by), defaultdict(list), {"role_map": [], "as_recorded": []}
    for split in range(SPLITS):
        rng = np.random.default_rng([11, split])
        o = list(rng.permutation(ids))
        a, b = len(ids) // 2, 3 * len(ids) // 4
        train, cal, test = o[:a], o[a:b], o[b:]
        orc = suite.ConformalExpansionOracle().fit([e for i in train for e in by[i]])
        probs = {c: dict(orc._ranked(c)) for c in {orc._ctx(e.role, e.model_class, e.depth) for e in ex}}
        score = lambda e: 1 - probs[orc._ctx(e.role, e.model_class, e.depth)].get(e.fragment_key, -math.inf)
        size = lambda e, t: max(1, sum(1 - p <= t for p in probs[orc._ctx(e.role, e.model_class, e.depth)].values()))
        cs = {i: np.array([min(score(e), 1e9) for e in by[i]]) for i in cal}
        ts = {i: np.array([score(e) for e in by[i]]) for i in test}
        # the set is never empty: the first candidate always stays
        first = {i: np.array([next(iter(probs[orc._ctx(e.role, e.model_class, e.depth)])) == e.fragment_key for e in by[i]]) for i in test}
        scores = {"expansion": np.concatenate(list(cs.values())), "workflow": np.array([s.max() for s in cs.values()]),
                  "one": np.array([rng.choice(s) for s in cs.values()])}
        for d in DELTAS:
            for name, s in scores.items():
                t = threshold(s, d)
                miss = {i: (ts[i] > min(t, 1e8)) & ~first[i] for i in test}
                out[name, d].append((np.concatenate(list(miss.values())).mean(), np.mean([m.mean() for m in miss.values()]),
                                     np.mean([m.any() for m in miss.values()]), np.mean([size(e, t) for i in test for e in by[i]])))
        if split < 20:
            for lab in rel:
                L = suite.Learned([e for i in train for e in by[i]], [e for i in cal for e in by[i]], {("", ""): [1.0]}, relabel=lab)
                for i in test:
                    for e in by[i]:
                        q, kids = dict(L.q((e.role, e.model_class, e.depth))), {L.relabel(r, m) for r, m in zip(e.child_roles, e.child_model_classes)}
                        rel[lab] += [(min(1, q.get(m, 0.0)), m in kids) for m in L.share]
    rows = []
    for (name, d), v in out.items():
        v = np.array(v)
        q = lambda j: {"mean": float(v[:, j].mean()), "lo": float(np.percentile(v[:, j], 2.5)), "hi": float(np.percentile(v[:, j], 97.5))}
        r = {"calibration": name, "target": d, "expansion_miss": q(0), "workflow_mean_miss": q(1), "any_miss": q(2), "set_size": q(3)}
        rows.append(r)
        print(f"{name:10s} target {d:<4} expansion {r['expansion_miss']['mean']:.3f} [{r['expansion_miss']['lo']:.3f},{r['expansion_miss']['hi']:.3f}]"
              f"  per-workflow mean {r['workflow_mean_miss']['mean']:.3f} [{r['workflow_mean_miss']['lo']:.3f},{r['workflow_mean_miss']['hi']:.3f}]"
              f"  any in workflow {r['any_miss']['mean']:.3f}  set size {r['set_size']['mean']:.2f}")
    reli = {k: reliability(v) for k, v in rel.items()}
    # generated workflows: oracle of the simulation suite, 200 fresh seeds
    fe = [suite.e13.expansions(s) for s in range(10_000, 11_000)]
    L = suite.Learned([e for r in fe[:800] for e in r], [e for r in fe[800:] for e in r], {("", ""): [1.0]})
    pairs, marg = [], []
    for s in range(20_000, 20_200):
        T, ctx = suite.generated(s)
        for i, c in ctx.items():
            q, g, kids = dict(L.q(c)), dict(L.marginal(c[0], c[1])), {T[x].model_class for x in T[i].children}
            pairs += [(min(1, q.get(m, 0.0)), m in kids) for m in L.share]
            marg += [(g.get(m, 0.0), m in kids) for m in L.share]
    reli |= {"generated": reliability(pairs), "generated_class_marginal": reliability(marg)}
    for k, r in reli.items():
        print(k, "n", r["n"], "calibration error", round(r["calibration_error"], 3), "Brier", round(r["brier"], 3),
              " ".join(f"{x['q']:.2f}->{x['observed']:.2f}({x['n']})" for x in r["bins"]))
    (HERE / "summary.json").write_text(json.dumps({"workflows": len(ids), "expansions": len(ex), "coverage": rows, "reliability": reli}, indent=1))
    suite.write_manifest(HERE, experiment="e18_coverage", params={"splits": SPLITS, "deltas": DELTAS})


if __name__ == "__main__":
    main()
