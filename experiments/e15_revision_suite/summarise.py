#!/usr/bin/env python3
"""Statistics of protocol B5 from the raw csv files. Writes summary.json and prints tables."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e13_corrected_headline"))
from analyze import holm, sign_p

TIE = 1e-3
RNG = lambda: np.random.default_rng(0)
S: dict = {}


def paired(base, new):
    """base / new: above 1 means `new` is faster. Ties: within 0.1%."""
    r = np.asarray(base, float) / np.asarray(new, float)
    rng = RNG()
    boot = np.concatenate([np.median(r[rng.integers(0, len(r), (250, len(r)))], axis=1) for _ in range(16)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    w, l = int((r > 1 + TIE).sum()), int((r < 1 - TIE).sum())
    return {"n": len(r), "median": float(np.median(r)), "lo": float(lo), "hi": float(hi),
            "gmean": float(np.exp(np.log(r).mean())), "q10": float(np.quantile(r, .1)), "q90": float(np.quantile(r, .9)),
            "wins": w, "ties": len(r) - w - l, "losses": l, "p": sign_p(w, l)}


def fmt(d):
    h = f" pH={d['p_holm']:.2g}" if "p_holm" in d else ""
    return f"{d['median']:.3f} [{d['lo']:.3f},{d['hi']:.3f}] gm {d['gmean']:.3f} {d['wins']}/{d['ties']}/{d['losses']}{h}"


def read(name):
    return pd.read_csv(HERE / f"{name}.csv.gz", keep_default_na=False, na_values=[])


def wide(df, col="policy", val="makespan"):
    return df.pivot_table(index="wf", columns=col, values=val, aggfunc="first")


PAIRS = [("horizon_eft", "reactive_eft"), ("horizon", "reactive"), ("reactive_eft", "reactive"), ("horizon_eft", "reactive"),
         ("horizon", "clairvoyant"), ("horizon_eft", "clairvoyant_eft"), ("horizon_eft_perfect", "reactive_eft"),
         ("chained_eft", "reactive_eft"), ("chained_eft", "horizon_eft"), ("awto_style", "reactive_eft"),
         ("horizon_eft", "awto_style"), ("specbox_style", "reactive_eft"), ("horizon_eft", "specbox_style"),
         ("declared", "reactive_eft"), ("declared_chained", "reactive_eft"), ("no_setup", "reactive_eft")]


def pair_table(df, tag, min_tasks=4, show=True):
    out = {}
    for new, base in PAIRS:
        res = {}
        for rho, g in df[df.n_tasks >= min_tasks].groupby("rho"):
            w = wide(g)
            res[rho] = paired(w[base], w[new])
        prim = {r: res[r]["p"] for r in (0.25, 1.13, 9.69)}
        for r, p in holm(prim).items():
            res[r]["p_holm"] = p
        out[f"{new} vs {base}"] = res
        if show:
            print(f"{tag} {new} vs {base}")
            for r in res:
                print(f"    rho {r:<5} {fmt(res[r])}")
    S[tag] = out


def main():
    m = read("main")
    pair_table(m, "generated")
    for k in (0, 8, 16):
        pair_table(m, f"generated_min{k}", k, show=False)
        print("sensitivity: at least", k, "tasks:", {r: round(v["median"], 3) for r, v in S[f"generated_min{k}"]["horizon_eft vs reactive_eft"].items()},
              "n", S[f"generated_min{k}"]["horizon_eft vs reactive_eft"][1.13]["n"])
    acc = ["cold_loads", "n_opened", "n_promoted", "n_expired", "n_refused_cap", "n_wasted_loads", "n_displacements", "setup_work_s",
           "setup_exposed_s", "wasted_load_s", "unpromoted_slot_s", "reload_s", "blocked_s", "W", "max_hidden_excess_s"]
    a = m[m.n_tasks >= 4].groupby(["rho", "policy"])[acc].mean().round(3)
    S["accounting"] = {f"{r}|{p}": v.to_dict() for (r, p), v in a.iterrows()}
    print("largest hidden setup beyond the parent's service:", m.max_hidden_excess_s.max())

    r = read("recorded")
    for lab, g in r.groupby("labels"):
        pair_table(g, f"recorded_{lab}", 1)
    print("recorded workflows", r.wf.nunique())

    c = read("cost")
    c = c[c.n_tasks >= 4]
    S["cost"] = {}
    for rho, g in c.groupby("rho"):
        base = wide(g[g.policy == "reactive"])["reactive"]
        for (pol, win, lam), h in g.groupby(["policy", "window", "lam"]):
            h = h.set_index("wf")
            d = paired(base, h.makespan.loc[base.index])
            d |= {"W": float(h.W.mean()), "refused": float(h.n_refused_cost.mean()), "opened": float(h.n_opened.mean()), "makespan_mean": float(h.makespan.mean()),
                  "J": {l: float((h.makespan + l * h.W).mean()) for l in (0.0, .01, .03, .1, .3, 1.0)}}
            S["cost"][f"{rho}|{pol}|{win}|{lam}"] = d
            print(f"cost rho {rho} {pol:9s} {win:9s} lam {str(lam):4s} {fmt(d)} W {d['W']:.0f} opened {d['opened']:.2f} J(lam) " +
                  " ".join(f"{v:.0f}" for v in d["J"].values()))

    x = read("rho_sweep")
    S["rho_sweep"] = {}
    for (srv, pl), g in x[x.n_tasks >= 4].groupby(["service", "placement"]):
        for pol in ("horizon", "horizon_perfect"):
            res = {}
            for rho, h in g.groupby("rho"):
                w = wide(h)
                res[rho] = paired(w.reactive, w[pol])
            S["rho_sweep"][f"{srv}|{pl}|{pol}"] = res
            print("rho sweep", srv, pl, pol, " ".join(f"{k}:{v['median']:.2f}/{v['gmean']:.2f}" for k, v in res.items()))
    ch = read("chains")
    S["chains"] = {}
    for srv, g in ch.groupby("service"):
        res = {}
        for rho, h in g.groupby("rho"):
            w = wide(h)
            q = w.reactive / w.horizon
            res[rho] = paired(w.reactive, w.horizon) | {"max": float(q.max()), "bound": (rho + 1) / max(rho, 1)}
        S["chains"][srv] = res
        print("chains", srv, " ".join(f"{k}: med {v['median']:.3f} max {v['max']:.3f} bound {v['bound']:.3f};" for k, v in res.items()))

    g = read("gamma_delta")
    g = g[g.n_tasks >= 4]
    S["sweeps"] = {}
    cols = ["n_displacements", "reload_s", "blocked_s", "n_wasted_loads", "n_expired", "n_refused_cap", "W"]
    for (rho, pl, f), h in g.groupby(["rho", "placement", "factor"]):
        base = wide(read_reactive(rho, pl))["m"]
        for lev, k in h.groupby("level"):
            k = k.set_index("wf")
            d = paired(base.loc[k.index], k.makespan) | {c_: float(k[c_].mean()) for c_ in cols}
            S["sweeps"][f"{rho}|{pl}|{f}|{lev}"] = d
            print(f"sweep rho {rho} {pl:11s} {f:16s} {lev:<5} {fmt(d)} displ {d['n_displacements']:.2f} blocked {d['blocked_s']:.0f} wasted {d['n_wasted_loads']:.2f}")

    n = read("scale")
    S["scale"] = {}
    for (rho, pl, k), h in n[n.n_tasks >= 4].groupby(["rho", "placement", "nodes"]):
        w = wide(h)
        d = S["scale"][f"{rho}|{pl}|{k}"] = paired(w.reactive, w.horizon) | {"reactive_median": float(w.reactive.median()), "horizon_median": float(w.horizon.median())}
        print(f"scale rho {rho} {pl:11s} nodes {k:<2} {fmt(d)}")

    o = read("optimum")
    S["optimum"] = {}
    for rho, h in o.groupby("rho"):
        w = wide(h)
        d = {p: paired(w[p], w.optimum_ahead) for p in w if p != "optimum_ahead"}
        S["optimum"][rho] = d
        print("optimum rho", rho, "n", len(w), "makespan / optimum with loading ahead:", {p: round(v["median"], 3) for p, v in d.items()},
              "gain of ahead over reactive optimum gm", round(d["optimum_reactive"]["gmean"], 3), "min ratio", min(float((w[p] / w.optimum_ahead).min()) for p in d))
    (HERE / "summary.json").write_text(json.dumps(S, indent=1, default=float))


_react = None


def read_reactive(rho, pl):
    """Reactive makespan for the sweep's workflows: gamma = 0 slots is the reactive policy."""
    global _react
    if _react is None:
        g = read("gamma_delta")
        _react = g[(g.factor == "gamma_slots") & (g.level.astype(float) == 0)]
    h = _react[(_react.rho == rho) & (_react.placement == pl) & (_react.n_tasks >= 4)]
    return h.assign(policy="m")


if __name__ == "__main__":
    main()
