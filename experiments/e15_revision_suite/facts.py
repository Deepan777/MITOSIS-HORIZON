#!/usr/bin/env python3
"""Numbers quoted in the text of the paper that are not in a table. Prints them; used for the number ledger."""
import numpy as np

import summarise as A
from summarise import holm

w = A.read("workflows")
g = w[(w.kind == "generated") & (w.tasks >= 4)]
for rho in (1.13, 9.69):
    p = g[g.rho == rho].pivot_table(index=["wf", "tasks", "depth", "width"], columns="policy", values="makespan").reset_index().sort_values("tasks").reset_index(drop=True)
    for q in ("cost", "warm_pool", "declared2"):
        r = p.reactive / p[q]
        t = [(int(p.tasks[i[0]]), int(p.tasks[i[-1]]), round(float(r[i].median()), 2)) for i in np.array_split(np.arange(len(p)), 3)]
        print(rho, q, "spearman", {k: round(float(p[k].corr(r, "spearman")), 2) for k in ("tasks", "depth", "width")}, "thirds by size", t)
for kind in ("generated", "recorded"):
    for rho in (1.13, 9.69):
        x = w[(w.kind == kind) & (w.tasks >= (4 if kind == "generated" else 0)) & (w.rho == rho)]
        print(kind, rho, x.groupby("policy")[["critical_cold", "critical_wait_s", "loads"]].mean().round(2).to_dict("index"))
d, P = A.read("confirm"), {}
d = d[d.n_tasks >= 4]
for a, b in (("reactive", "cost_marginal"), ("reactive", "cost_oracle"), ("warm_pool", "cost_marginal"), ("warm_pool", "cost_oracle")):
    for rho in (.25, 1.13, 9.69):
        x = A.wide(d[d.rho == rho])
        P[a, b, rho] = A.paired(x[a], x[b])["p"]
print("confirm holm", {k: f"{v:.2g}" for k, v in holm(P).items()})
s = A.read("scarcity")
s = s[s.n_tasks >= 4]
print("scarcity n", s.wf.nunique())
for eta in sorted(s.eta.unique()):
    for rho in (1.13, 9.69):
        x = A.wide(s[(s.eta == eta) & (s.rho == rho) & (s.classes == 12)])
        print("K=12", eta, rho, {q: A.fmt(A.paired(x.reactive, x[q]))[:22] for q in ("warm_pool", "cost_marginal", "declared", "declared2")})
n = A.read("scale")
n = n[n.n_tasks >= 4]
for pl in ("round_robin", "eft"):
    for rho in (1.13, 9.69):
        o = {}
        for k in (1, 2, 3, 6, 12, 24):
            x = A.wide(n[(n.rho == rho) & (n.nodes == k) & (n.placement == pl)])
            o[k] = round(A.paired(x.reactive, x.horizon)["median"], 3)
        print("scale", pl, rho, o)
