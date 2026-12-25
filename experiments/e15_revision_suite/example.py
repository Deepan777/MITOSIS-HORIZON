#!/usr/bin/env python3
"""Worked example: small recorded workflows with one correct and one wrong prediction. Usage: example.py [RUN_ID]"""
import importlib.util
import sys
from pathlib import Path
want = sys.argv[1] if len(sys.argv) > 1 else None
sys.argv = sys.argv[:1]
_s = importlib.util.spec_from_file_location("suite", Path(__file__).with_name("run.py"))
S = importlib.util.module_from_spec(_s)
_s.loader.exec_module(S)
from collections import Counter
from mitosis.sim.residency_engine import NO_MODEL, Simulator
import json
from dataclasses import asdict

for (rid, rs, pb), labels, learned, ctx in S.recorded_jobs():
    if labels != "role_map" or (want and want not in rid):
        continue
    T = S.recorded_tasks(rs, labels)                       # recorded seconds
    top = {i: learned.top(c)[0] for i, c in ctx.items()}
    q = {i: learned.q(c) for i, c in ctx.items()}
    kids = {i: tuple(T[c].model_class for c in t.children if T[c].model_class != NO_MODEL) for i, t in T.items()}
    roles = Counter(c[0].value for c in ctx.values())
    good = [i for i in T if kids[i] and set(kids[i]) == set(top[i])]
    bad = [i for i in T if set(top[i]) - set(kids[i])]
    if not want:
        if good and bad and roles["planner"] and roles["coder"] and roles["verifier"]:
            print(rid, len(T), dict(roles), "good", [ctx[i][0].value for i in good], "bad", [ctx[i][0].value for i in bad])
        continue
    z = {"large": 0, "medium": 0, "small": 0}
    for i, t in sorted(T.items()):
        print(i, "parent", t.parent, ctx[i], t.model_class, f"{t.service_s:.2f}s", "top", top[i], "q", [(m, round(p, 2)) for m, p in q[i]], "kids", kids[i])
    z = 1.13 * pb
    e = dict(zeta=z, p_bar=pb, placement="eft", n_nodes=3)
    out = {"run": rid, "zeta": z, "p_bar": pb}
    for name, k in {"reactive": {}, "HORIZON(gamma)": dict(predictions=top, gamma=.5, ttl=2 * (z + pb)), "warm pool": dict(warm=learned.warm())}.items():
        sim = Simulator(T, **e, **k)
        m = asdict(sim.run())
        out[name] = {"makespan": m["makespan"], "opened": m["n_opened"], "promoted": m["n_promoted"], "wasted_slot_s": m["unpromoted_slot_s"],
                     "tasks": {i: {a: (round(b, 2) if isinstance(b, float) else b) for a, b in x.items()} for i, x in sim.trace.items()}}
        print(name, round(m["makespan"], 2), {a: (round(b, 2) if isinstance(b, float) else b) for a, b in m.items() if b})
        for i, x in out[name]["tasks"].items():
            print("   ", i, x, "end", round(sim.finish[i], 2))
    print("zeta", round(z, 2), "p_bar", round(pb, 2))
    Path(__file__).with_name("example.json").write_text(json.dumps(out, indent=1))
