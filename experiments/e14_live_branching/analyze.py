#!/usr/bin/env python3
"""Analysis of the live test (protocol B4 and B6). Written before the main stage had finished.
Usage: analyze.py RESULTS_DIR [FIGDIR TABDIR]
Needs main.jsonl; uses scarce.jsonl, concurrency.jsonl and large.jsonl when present."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "e15_revision_suite"), str(HERE.parents[1])]
import summarise as A

RES = Path(sys.argv[1])
FIGDIR, TABDIR = (Path(sys.argv[2]), Path(sys.argv[3])) if len(sys.argv) > 3 else (None, None)
NAME = {"reactive": "Round-robin", "horizon": "HORIZON($\\gamma$), round-robin", "reactive_eft": "Reactive", "horizon_eft": "HORIZON($\\gamma$)",
        "cost_eft": "HORIZON, cost test", "warm_eft": "Warm pool", "declared2_eft": "Declared graph, two levels"}
S = {}


def read(stage):
    p = RES / f"{stage}.jsonl"
    if not p.exists():
        return None
    rows, loads, bad, last = [], [], [], {}
    for line in p.open(encoding="utf-8"):
        r = json.loads(line)
        if r["error"]:
            bad.append((r["key"], str(r["error"])[:120]))
        else:
            last.setdefault(r["key"], r)              # the first run without an error counts
    for r in last.values():
        m, q = r["measured"], r["predicted"]
        base = {"wf": r["wf"], "kind": r["kind"], "rho": r["rho"], "rho_realised": r["rho_realised"], "policy": r["policy"], "rep": int(r["key"].split("|")[-1])}
        rows.append(base | {"n_tasks": m["n_tasks"], "measured": m["makespan"], "predicted": q["makespan"], "cold": m["cold_loads"], "spec": m["n_spec_loads"],
                            "setup_work": m["setup_work_s"]})
        loads += [base | {k: x[k] for k in ("m", "node", "spec", "used", "create", "ready", "deleted")} for x in r["loads"]]
    missing = sorted({k for k, _ in bad} - set(last))
    print(f"\n== {stage}: {len(rows)} runs kept, {len(bad)} with an error (repeated), {len(missing)} without a clean run", bad[:5], missing)
    S[stage] = {"runs": len(rows), "errors": bad, "missing": missing}
    return pd.DataFrame(rows), pd.DataFrame(loads)


def per_workflow(d, col):
    """Median over repeats, one row per workflow, one column per policy; only workflows measured under every policy."""
    return d.pivot_table(index="wf", columns="policy", values=col, aggfunc="median").dropna()


def agreement(d, stage):
    r = d.measured / d.predicted
    out = {"n": len(d), "median": float(r.median()), "q05": float(r.quantile(.05)), "q95": float(r.quantile(.95)), "max": float(r.max()), "min": float(r.min()),
           "corr_log": float(np.corrcoef(np.log(d.measured), np.log(d.predicted))[0, 1]), "median_excess_s": float((d.measured - d.predicted).median())}
    by = {str(k): {"median": float(g.median()), "q05": float(g.quantile(.05)), "q95": float(g.quantile(.95)), "n": len(g)} for k, g in r.groupby([d.rho, d.policy])}
    reps = d.pivot_table(index=["wf", "rho", "policy"], columns="rep", values="measured").dropna()
    if reps.shape[1] >= 2:
        out["repeat_ratio_median"] = float((reps.max(axis=1) / reps.min(axis=1)).median())
        out["repeat_ratio_q95"] = float((reps.max(axis=1) / reps.min(axis=1)).quantile(.95))
    S[stage]["agreement"] = out | {"by_cell": by}
    print("measured/predicted", {k: round(v, 3) for k, v in out.items()})
    for rho, g in d.groupby("rho"):
        print("  rho", rho, "realised", round(g.rho_realised.median(), 2), "| measured/predicted by policy", (g.measured / g.predicted).groupby(g.policy).median().round(3).to_dict())


def ratios(d, stage, pols, base="reactive_eft"):
    res = {}
    for rho, g in d.groupby("rho"):
        m, p = per_workflow(g, "measured"), per_workflow(g, "predicted")
        p = p.loc[m.index]
        for pol in pols:
            b = "reactive" if pol == "horizon" else base
            if pol not in m or b not in m:
                continue
            a, q = A.paired(m[b], m[pol]), A.paired(p[b], p[pol])
            if pol == "reactive":
                a, q = A.paired(m[pol], m[base]), A.paired(p[pol], p[base])      # gain of residency-aware placement
            err = np.log(m[b] / m[pol]) - np.log(p[b] / p[pol])
            res[pol, rho] = {"measured": a, "predicted": q, "log_error_abs_median": float(err.abs().median()), "same_side": float(((m[b] / m[pol] > 1) == (p[b] / p[pol] > 1)).mean())}
            print(f"  rho {rho} {pol:14s} measured {A.fmt(a)} | predicted {q['median']:.3f} | median |log error| {err.abs().median():.3f}")
    S[stage]["ratios"] = {f"{p}|{r}": v for (p, r), v in res.items()}
    return res


def waste(L, stage):
    L = L.assign(setup=L.ready - L.create)
    g = L.groupby("policy")
    t = pd.DataFrame({"loads": g.size(), "speculative": g.spec.sum(), "unused": g.used.apply(lambda s: int((~s.astype(bool)).sum())), "setup_s": g.setup.sum(),
                      "unused_setup_s": L[~L.used.astype(bool)].groupby("policy").setup.sum()}).fillna(0)
    n = L.groupby("policy").apply(lambda x: x[["wf", "rho", "rep"]].drop_duplicates().shape[0], include_groups=False)
    t["loads_per_run"] = t.loads / n
    t["setup_per_run_s"] = t.setup_s / n
    print(t.round(2).to_string())
    z = L.groupby("m").setup.describe(percentiles=[.05, .5, .95]).round(2)
    print(z.to_string())
    S[stage]["loads"] = t.to_dict("index")
    S[stage]["setup_by_class"] = z.to_dict("index")
    return t


def put(name, rows):
    if TABDIR:
        (TABDIR / f"{name}.tex").write_text("% generated by e14_live_branching/analyze.py\n" + "\n".join(rows) + "\n", encoding="utf-8", newline="\n")
        print("---", name, *rows, sep="\n")


def cell(v):
    return f"{v['median']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}]"


main = read("main")
d, L = main
agreement(d, "main")
R = {("main", *k): v for k, v in ratios(d, "main", ["reactive", "horizon", "horizon_eft", "cost_eft", "warm_eft", "declared2_eft"]).items()}
print("whole scheduler against round-robin placement (added after the results were known, no test)")
S["main"]["against_round_robin"] = {}
for rho, g in d.groupby("rho"):
    w = per_workflow(g, "measured")
    for p in ("reactive_eft", "horizon_eft", "cost_eft", "warm_eft", "declared2_eft"):
        S["main"]["against_round_robin"][f"{p}|{rho}"] = v = A.paired(w["reactive"], w[p])
        print(f"  rho {rho} {p:14s} {A.fmt(v)}")
waste(L, "main")
sc = read("scarce")
if sc:
    agreement(sc[0], "scarce")
    R |= {("scarce", *k): v for k, v in ratios(sc[0], "scarce", ["horizon_eft", "cost_eft", "warm_eft", "declared2_eft"]).items()}
    waste(sc[1], "scarce")
prim = {(st, p, r): R[st, p, r]["measured"]["p"] for st, ps in (("main", ("warm_eft", "cost_eft")), ("scarce", ("warm_eft", "declared2_eft"))) for p in ps for r in (1.0, 8.0) if (st, p, r) in R}
H = A.holm(prim)
S["primary_holm"] = {"|".join(map(str, k)): v for k, v in H.items()}
print("\nHolm over", len(prim), {k: f"{v:.3g}" for k, v in H.items()})

rows = []
for pol in ("reactive", "horizon", "horizon_eft", "cost_eft", "warm_eft", "declared2_eft"):
    c = []
    for st in ("main", "scarce"):
        for rho in (1.0, 8.0):
            v = R.get((st, pol, rho))
            c.append(f"{cell(v['measured'])} & {v['predicted']['median']:.2f}" if v else "-- & --")
    label = "Residency-aware placement" if pol == "reactive" else NAME[pol]
    rows.append(f"{label} & " + " & ".join(c) + " \\\\")
put("live_rows", rows)

for st in ("concurrency", "large"):
    x = read(st)
    if x:
        agreement(x[0], st)
        x[0]["level"] = x[0].wf.str[1:3].where(x[0].wf.str.startswith("K"))
        for lv, g in (x[0].groupby("level") if st == "concurrency" else [("all", x[0])]):
            print(" level", lv)
            S[st].setdefault("levels", {})[lv] = {}
            for rho, h in g.groupby("rho"):
                w, q = per_workflow(h, "measured"), per_workflow(h, "predicted")
                S[st]["levels"][lv][str(rho)] = {p: {"measured": float((w.reactive_eft / w[p]).median()), "predicted": float((q.reactive_eft / q[p]).median()), "n": len(w)} for p in w if p != "reactive_eft"}
                print("  ", rho, {k: {a: round(b, 3) for a, b in v.items()} for k, v in S[st]["levels"][lv][str(rho)].items()})
        waste(x[1], st)
        if st == "large":                             # paired ratios with intervals, and every workflow for the supplement
            ratios(x[0], st, ["cost_eft", "warm_eft", "declared2_eft"])
            W = {rho: per_workflow(h, "measured") for rho, h in x[0].groupby("rho")}
            put("live_large_rows", [f"{k} & " + " & ".join(f"{W[r].reactive_eft[k]:.0f} & " + " & ".join(f"{W[r].reactive_eft[k] / W[r][p][k]:.2f}" for p in ("cost_eft", "warm_eft", "declared2_eft"))
                                                            for r in (1.0, 8.0)) + r" \\" for k in sorted(W[1.0].index)])
        if st == "concurrency":                       # every draw, for the supplement
            W = {rho: per_workflow(h, "measured") for rho, h in x[0].groupby("rho")}
            S[st]["draws"] = {str(r): {p: {"faster": int((w.reactive_eft > w[p]).sum()), "n": len(w), "median": float((w.reactive_eft / w[p]).median())} for p in w if p != "reactive_eft"} for r, w in W.items()}
            print(S[st]["draws"])
            put("live_conc_rows", [f"{int(k[1:3])} & {' abc'[1 + 'abc'.index(k[3])]} & " + " & ".join(
                f"{W[r].reactive_eft[k]:.0f} & " + " & ".join(f"{W[r].reactive_eft[k] / W[r][p][k]:.2f}" for p in ("cost_eft", "warm_eft", "declared2_eft")) for r in (1.0, 8.0)) + r" \\" for k in sorted(W[1.0].index)])

(RES / "summary.json").write_text(json.dumps(S, indent=1, default=str))
if FIGDIR:
    from analysis.manifest import write_manifest
    write_manifest(RES, experiment="e14_live_branching", params={st: S[st]["runs"] for st in ("main", "scarce", "concurrency", "large") if st in S}, extra={"errors": {st: S[st]["errors"] for st in S if "errors" in S[st]}})

if FIGDIR:
    sys.argv = [sys.argv[0], str(FIGDIR)]
    import figures as F
    STY = {"reactive": ("#777777", "v", "Round-robin"), "horizon": ("#c08aa6", "D", "HORIZON($\\gamma$), round-robin"), "reactive_eft": ("#333333", "x", "Reactive"),
           "horizon_eft": ("#8e2468", "D", "HORIZON($\\gamma$)"), "cost_eft": ("#00a07f", "^", "HORIZON (cost test)"), "warm_eft": ("#1f6fd0", "o", "Warm pool"),
           "declared2_eft": ("#e8641f", "s", "Declared graph, 2 levels")}
    fig, ax = F.plt.subplots(1, 3, figsize=(F.WIDE, 2.7), layout="constrained", gridspec_kw={"width_ratios": [1, 1.15, 1.15]})
    al = d if not sc else pd.concat([d, sc[0]])
    hi = max(al.measured.max(), al.predicted.max()) * 1.1
    lo = min(al.measured.min(), al.predicted.min()) * .9
    ax[0].plot([lo, hi], [lo, hi], color=F.MUTED, lw=.8, ls=":")
    for p, g in al.groupby("policy"):
        c, mk, _ = STY[p]
        ax[0].plot(g.predicted, g.measured, ls="", marker=mk, ms=2.6, color=c, alpha=.55, mew=.5)
    ax[0].set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), xlabel="Predicted makespan (s)", ylabel="Measured makespan (s)")
    tk = [t for t in (10, 20, 50, 100, 200, 500) if lo < t < hi]
    for f in (ax[0].set_xticks, ax[0].set_yticks):
        f(tk, map(str, tk))
    ax[0].minorticks_off()
    rng = np.random.default_rng(0)
    for a, (st, data, ps, title) in zip(ax[1:], (("main", d, ("horizon_eft", "cost_eft", "warm_eft", "declared2_eft"), "24 workflows, 3 classes"),
                                                ("scarce", sc[0] if sc else None, ("horizon_eft", "cost_eft", "warm_eft", "declared2_eft"), "12 workflows, 12 classes"))):
        F.ref(a)
        if data is None:
            continue
        for j, rho in enumerate((1.0, 8.0)):
            w = per_workflow(data[data.rho == rho], "measured")
            for k, p in enumerate(ps):
                c, mk, lab = STY[p]
                r, x = w.reactive_eft / w[p], j * 5 + k
                a.plot(x + rng.uniform(-.25, .25, len(r)), r, ".", color=c, ms=3, alpha=.45, mew=0)
                s = R[st, p, rho]
                a.errorbar(x, s["measured"]["median"], yerr=[[s["measured"]["median"] - s["measured"]["lo"]], [s["measured"]["hi"] - s["measured"]["median"]]], color=c, marker=mk,
                           ms=5, mec="white", mew=.5, capsize=2, elinewidth=.9, label=lab if j == 0 else None)
                a.plot([x - .4, x + .4], [s["predicted"]["median"]] * 2, color=F.INK, lw=1.1, label="Predicted median" if j == 0 and k == len(ps) - 1 else None)
        F.logy(a, (.7, 1, 1.3, 1.7, 2.2, 3))
        a.set_xticks([1.5, 6.5], ["$\\rho$ = 1", "$\\rho$ = 8"])
        a.set_title(title, fontsize=7.5, pad=3)
    ax[1].set_ylabel("Reactive / policy makespan")
    h, l = ax[1].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncols=5)
    F.save(fig, "fig_live")
