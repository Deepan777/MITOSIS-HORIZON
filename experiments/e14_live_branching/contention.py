#!/usr/bin/env python3
"""Why live runs take longer than predicted (exploratory, written after the main stage was seen).
Each load's setup time over its calibrated value, against what else ran while it loaded; each task's
service time over its target, against loads on its node; then the simulator with the fitted slow-down.
Usage: contention.py RESULTS_DIR [STAGE ...]"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(sys.argv[1])
CAL = {k: {m: c["zeta"] for m, c in json.load(open(RES / f))["classes"].items()} for k, f in (("", "calibration.json"), ("large", "calibration_large.json")) if (RES / f).exists()}
alias = json.load(open(Path(__file__).parent / "main.json"))["alias"]   # scarce classes c00..c11 -> model file
out = {}
for st in sys.argv[2:] or ["main"]:
    L, T, cal = [], [], CAL.get(st, CAL[""])       # the 7B stage has its own calibration
    for line in open(RES / f"{st}.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["error"]:
            continue
        loads = [l for l in r["loads"] if l["ready"] is not None]
        tasks = [(v["node"], v["start"], v["end"], r["target_service"][i]) for i, v in r["tasks"].items() if r["target_service"][i] > .1]
        ov = lambda a, b, c, d: max(0.0, min(b, d) - max(a, c))
        for l in loads:
            a, b = l["create"], l["ready"]
            z = cal.get(l["m"], cal.get(alias.get(l["m"])))
            L.append({"rho": r["rho"], "policy": r["policy"], "m": l["m"], "ratio": (b - a) / z if z else np.nan, "excess": b - a - z if z else np.nan,
                      "same_node": sum(ov(a, b, k["create"], k["ready"]) for k in loads if k is not l and k["node"] == l["node"]) / (b - a),
                      "other_node": sum(ov(a, b, k["create"], k["ready"]) for k in loads if k["node"] != l["node"]) / (b - a),
                      "serving": sum(ov(a, b, s, e) for n, s, e, _ in tasks if n == l["node"]) / (b - a)})
        for n, s, e, tgt in tasks:
            T.append({"rho": r["rho"], "policy": r["policy"], "ratio": (e - s) / tgt, "loading": sum(ov(s, e, k["create"], k["ready"]) for k in loads if k["node"] == n) / (e - s)})
    L, T = pd.DataFrame(L), pd.DataFrame(T)
    print(f"\n== {st}: {len(L)} loads, {len(T)} model tasks")
    alone = L[(L.same_node < .05) & (L.other_node < .05) & (L.serving < .05)]
    print("setup / calibrated: all", round(L.ratio.median(), 3), "| alone", round(alone.ratio.median(), 3), len(alone))
    print(L.assign(same=pd.cut(L.same_node, [-1, .05, .5, 9]), other=pd.cut(L.other_node, [-1, .05, .5, 1.1, 9])).groupby(["same", "other"], observed=True).ratio.agg(["median", "size"]).round(2).to_string())
    X = np.column_stack([np.ones(len(L)), L.same_node, L.other_node, L.serving])
    ok = L.ratio.notna()
    use = [0] + [j for j in (1, 2, 3) if X[:, j].mean() > .001]    # one slot per node: nothing else can share it with a load
    b = np.zeros(4)
    b[use] = np.linalg.lstsq(X[ok][:, use], L.ratio[ok], rcond=None)[0]
    print("setup ratio = %.2f + %.2f same-node loads + %.2f other-node loads + %.2f serving on the node" % tuple(b))
    print(L.groupby(["rho", "policy"])[["ratio", "same_node", "other_node", "serving"]].agg("mean").round(2).to_string())
    print("service / target: no load on node", round(T[T.loading < .05].ratio.median(), 3), "| load during all of it", round(T[T.loading > .9].ratio.median(), 3), int((T.loading > .9).sum()))
    out[st] = {"n_loads": len(L), "setup_ratio_median": L.ratio.median(), "setup_ratio_alone": alone.ratio.median(), "n_alone": len(alone), "fit": list(map(float, b)),
               "service_ratio_no_load": T[T.loading < .05].ratio.median(), "service_ratio_loading": T[T.loading > .9].ratio.median(), "n_service_loading": int((T.loading > .9).sum()),
               "by_policy": {f"{p}|{r}": v for (r, p), v in L.groupby(["rho", "policy"]).ratio.median().items()}}
(RES / "contention.json").write_text(json.dumps(out, indent=1, default=float))
