#!/usr/bin/env python3
"""Feature ablation of the oracle over the 200 splits of run.py, target 0.1. Usage: features.py <trace directory>"""
import itertools
import json
import math
import sys
from collections import Counter, defaultdict

import importlib.util
from pathlib import Path

_s = importlib.util.spec_from_file_location("coverage", Path(__file__).with_name("run.py"))
cov_ = importlib.util.module_from_spec(_s)
_s.loader.exec_module(cov_)
HERE, SPLITS, suite, threshold = cov_.HERE, cov_.SPLITS, cov_.suite, cov_.threshold
import numpy as np

F = ("role", "model_class", "depth")


def main():
    ex, _ = suite.load_recorded()
    by = defaultdict(list)
    for e in ex:
        by[e.run_id].append(e)
    ids, out = sorted(by), {}
    for k in range(4):
        for sub in itertools.combinations(F, k):
            ctx = {id(e): (e.role.value if "role" in sub else "", e.model_class if "model_class" in sub else "", min(e.depth, 3) if "depth" in sub else 0) for e in ex}
            res = []
            for split in range(SPLITS):
                o = list(np.random.default_rng([11, split]).permutation(ids))
                a, b = len(ids) // 2, 3 * len(ids) // 4
                n = defaultdict(Counter)
                for i in o[:a]:
                    for e in by[i]:
                        n[ctx[id(e)]][e.fragment_key] += 1
                glob = sum(n.values(), Counter())
                p = {}
                for c in set(ctx.values()):
                    d = n.get(c) or glob
                    t = sum(d.values())
                    p[c] = dict(sorted(((f, x / t) for f, x in d.items()), key=lambda y: (-y[1], y[0])))
                s = lambda e: 1 - p[ctx[id(e)]].get(e.fragment_key, 0.0)
                t = min(1 - 1e-12, threshold([s(e) for i in o[a:b] for e in by[i]], .1))
                size = {c: max(1, sum(1 - q <= t for q in d.values())) for c, d in p.items()}
                first = {c: next(iter(d)) for c, d in p.items()}
                miss = wrong = cov = m = z = 0
                for i in o[b:]:
                    for e in by[i]:
                        c = ctx[id(e)]
                        hit = s(e) <= t or first[c] == e.fragment_key
                        m, miss, z = m + 1, miss + (not hit), z + size[c]
                        if hit:
                            cov += 1
                            wrong += sorted(x for _, x in first[c]) != sorted(e.child_model_classes)
                res.append((miss / m, z / m, wrong / cov))
            r = np.array(res)
            out[" + ".join(sub) or "none"] = {k: [float(r[:, j].mean()), *map(float, np.percentile(r[:, j], [2.5, 97.5]))] for j, k in enumerate(("miss", "size", "epsilon"))} | {
                "splits_above_target": float((r[:, 0] > .1).mean())}
    for k, v in out.items():
        print(f"{k:28s} miss {v['miss'][0]:.3f} [{v['miss'][1]:.3f},{v['miss'][2]:.3f}] above target in {v['splits_above_target']:.0%} of splits  size {v['size'][0]:.2f} [{v['size'][1]:.2f},{v['size'][2]:.2f}]  eps {v['epsilon'][0]:.3f}")
    (HERE / "features.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
