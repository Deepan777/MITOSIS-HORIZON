#!/usr/bin/env python3
"""Vector figures of the paper from the raw csv files. Usage: figures.py OUTDIR [NAME ...]"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np

import summarise as A

OUT = Path(sys.argv[1])
COL, WIDE = 3.5, 7.2
INK, MUTED, GRID = "#1a1a1a", "#5f5f5f", "#dddddd"
STYLE = {  # colour and marker follow the policy in every figure
    "warm_pool": ("Warm pool", "#1f6fd0", "o", "-"), "declared2": ("Declared graph, 2 levels", "#e8641f", "s", "-"),
    "cost_marginal": ("HORIZON (cost test)", "#00a07f", "^", "-"), "top": ("HORIZON($\\gamma$)", "#8e2468", "D", "--"),
    "horizon": ("HORIZON($\\gamma$)", "#8e2468", "D", "--")}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 8,
                     "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": MUTED, "axes.linewidth": .6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .5, "axes.axisbelow": True,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "legend.frameon": False, "pdf.fonttype": 42,
                     "lines.linewidth": 1.4, "lines.markersize": 4.5})


def line(ax, x, stats, pol, label=None):
    name, c, mk, ls = STYLE[pol]
    m, lo, hi = (np.array([s[k] for s in stats]) for k in ("median", "lo", "hi"))
    ax.errorbar(x, m, yerr=[m - lo, hi - m], color=c, marker=mk, ls=ls, capsize=2, elinewidth=.9, mec="white", mew=.5, label=label or name)


def ref(ax):
    ax.axhline(1, color=MUTED, lw=.8, zorder=1)


def logy(ax, ticks):
    ax.set_yscale("log")
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(ticks[0] * .9, ticks[-1] * 1.12)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=.02)
    plt.close(fig)
    print(name)


def regime():
    d = A.read("regime")
    d = d[d.n_tasks >= 4]
    fig, ax = plt.subplots(2, 3, figsize=(WIDE, 3.9), sharex=True, sharey=True, layout="constrained")
    for i, eta in enumerate((0.0, .35)):
        for j, rho in enumerate((0.25, 1.13, 9.69)):
            a, g = ax[i, j], d[(d.eta == eta) & (d.rho == rho)]
            ks = sorted(g.classes.unique())
            ref(a)
            a.axvline(1, color=MUTED, lw=.7, ls=":")
            for p in ("warm_pool", "declared2", "cost_marginal"):
                st = []
                for k in ks:
                    w = A.wide(g[g.classes == k])
                    st.append(A.paired(w.reactive, w[p]))
                line(a, [k / 6 for k in ks], st, p)
            a.set_xscale("log")
            a.set_xticks([k / 6 for k in ks], ["0.5", "", "1", "1.3", "2", "4"])
            a.minorticks_off()
            logy(a, (.8, 1, 1.3, 1.7, 2.2, 3, 3.6))
            a.set_title(f"$\\rho$ = {rho}, " + ("class follows parent" if eta == 0 else "35% of classes random"), fontsize=7.5, pad=3)
    fig.supxlabel("Model classes per residency slot", fontsize=8)
    fig.supylabel("Reactive makespan / policy makespan", fontsize=8)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncols=3)
    save(fig, "fig_regime")


def confirm():
    d = A.read("confirm")
    d = d[d.n_tasks >= 4]
    fig, ax = plt.subplots(figsize=(COL, 2.5), layout="constrained")
    ref(ax)
    pols, rng = ("top", "cost_marginal", "declared2", "warm_pool"), np.random.default_rng(0)
    for j, rho in enumerate((0.25, 1.13, 9.69)):
        w = A.wide(d[d.rho == rho])
        for i, p in enumerate(pols):
            name, c, mk, _ = STYLE[p]
            r = (w.reactive / w[p]).to_numpy()
            x = j * 5 + i
            ax.scatter(x + rng.uniform(-.3, .3, len(r)), r, s=2, color=c, alpha=.28, lw=0, rasterized=False)
            s = A.paired(w.reactive, w[p])
            ax.errorbar(x, s["median"], yerr=[[s["median"] - s["lo"]], [s["hi"] - s["median"]]], color=INK, marker=mk, mfc=c, mec="white", mew=.6, ms=6, capsize=3, elinewidth=1,
                        label=name if j == 0 else None, ls="none")
    logy(ax, (.5, .7, 1, 1.5, 2, 3, 4))
    ax.set_xticks([1.5, 6.5, 11.5], [f"$\\rho$ = {r}" for r in (0.25, 1.13, 9.69)])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Reactive / policy makespan")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncols=2, columnspacing=1, handletextpad=.3)
    save(fig, "fig_confirm")


def runs(ax, x, r, c, width):
    rng = np.random.default_rng(1)
    ax.scatter(x + rng.uniform(-width, width, len(r)), r, s=1.6, color=c, alpha=.25, lw=0)


def sweeps():
    g = A.read("gamma_delta")
    g = g[g.n_tasks >= 4]
    g["level"] = g.level.astype(float)
    fig, ax = plt.subplots(2, 2, figsize=(COL, 3.5), sharey=True, layout="constrained")
    for i, rho in enumerate((1.13, 9.69)):
        base = A.wide(g[(g.rho == rho) & (g.placement == "round_robin") & (g.factor == "gamma_slots") & (g.level == 0)].assign(policy="m"))["m"]
        for j, (f, lab) in enumerate((("gamma_slots", "Slots allowed, $\\lfloor\\gamma S\\rfloor$"), ("injected_delta", "Miscoverage $\\delta$"))):
            a, h = ax[i, j], g[(g.rho == rho) & (g.placement == "round_robin") & (g.factor == f)]
            ref(a)
            lv, st = sorted(h.level.unique()), []
            for q, l in enumerate(lv):
                k = h[h.level == l].set_index("wf").makespan
                r = (base.loc[k.index] / k).to_numpy()
                runs(a, q, r, STYLE["horizon"][1], .25)
                st.append(A.paired(base.loc[k.index], k))
            line(a, range(len(lv)), st, "horizon")
            a.set_xticks(range(len(lv)), [f"{l:g}" for l in lv])
            logy(a, (.6, .8, 1, 1.3, 1.7, 2.2))
            a.grid(axis="x", visible=False)
            a.text(.03, .97, f"$\\rho$ = {rho}", transform=a.transAxes, va="top", fontsize=7.5)
            if i:
                a.set_xlabel(lab)
    fig.supylabel("Reactive / HORIZON($\\gamma$) makespan", fontsize=8)
    save(fig, "fig_sweeps")


def scale():
    n = A.read("scale")
    n = n[n.n_tasks >= 4]
    fig, ax = plt.subplots(1, 2, figsize=(COL, 1.9), sharey=True, layout="constrained")
    for a, rho in zip(ax, (1.13, 9.69)):
        ref(a)
        g, st = n[(n.rho == rho) & (n.placement == "round_robin")], []
        ks = sorted(g.nodes.unique())
        for q, k in enumerate(ks):
            w = A.wide(g[g.nodes == k])
            runs(a, q, (w.reactive / w.horizon).to_numpy(), STYLE["horizon"][1], .25)
            st.append(A.paired(w.reactive, w.horizon))
        line(a, range(len(ks)), st, "horizon")
        a.set_xticks(range(len(ks)), ks)
        logy(a, (.6, .8, 1, 1.3, 1.7, 2.2))
        a.grid(axis="x", visible=False)
        a.set_xlabel("Worker nodes")
        a.text(.03, .97, f"$\\rho$ = {rho}", transform=a.transAxes, va="top", fontsize=7.5)
    ax[0].set_ylabel("Reactive / HORIZON($\\gamma$)")
    save(fig, "fig_scale")


def chains():
    d = A.read("chains")
    fig, ax = plt.subplots(figsize=(COL, 2.1), layout="constrained")
    x = np.geomspace(.1, 10, 200)
    ax.plot(x, (x + 1) / np.maximum(x, 1), color=INK, lw=1, ls="--", label="One-level bound")
    for srv, p, lab in (("constant", "warm_pool", "Constant service"), ("generator", "declared2", "Heavy-tailed service")):
        g, st = d[d.service == srv], []
        rs = sorted(g.rho.unique())
        for r in rs:
            w = A.wide(g[g.rho == r])
            st.append(A.paired(w.reactive, w.horizon))
        line(ax, rs, st, p, lab)
    ax.set_xscale("log")
    ax.set_xticks([.1, .3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
    ax.minorticks_off()
    ax.set_xlabel("Setup-cost ratio $\\rho$")
    ax.set_ylabel("Reactive / anticipatory")
    ax.legend(loc="upper right")
    save(fig, "fig_chain")


ALL = {"regime": regime, "confirm": confirm, "sweeps": sweeps, "scale": scale, "chains": chains}
if __name__ == "__main__":
    for n in sys.argv[2:] or ALL:
        ALL[n]()
