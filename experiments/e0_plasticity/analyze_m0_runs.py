#!/usr/bin/env python3
"""Turns raw M0 run directories into the gate verdict, summary.json and figure
(M0 sec 0.7). Regenerates entirely from raw data -- CLAUDE.md rule 9.

The M0 gate is a CONJUNCTION and this script reports it as one:

    H1: fraction of nodes whose role has H(v) > 1 bit  >= 0.40
    H2: measured zeta / p_bar                          >  5     on some tier

`compute_plasticity_stats.py` answers H1 only; it has no access to zeta, which
is measured per (machine_type, model) by serving/run_m0.py and lands in each
run's zeta_measured.json. Joining the two is what produces an actual verdict,
so it happens here, over whatever runs are given.

Both conjuncts are always printed, with their inputs, even when one of them
makes the overall verdict moot. A gate that fails for a stated, measured
reason is a result; a gate reported as a bare FAIL is not.

Usage:
  python3 experiments/e0_plasticity/analyze_m0_runs.py runs/m0-*/ --out experiments/e0_plasticity
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from mitosis.model.entropy import hill_tail_index, is_heavy_tailed, shannon_entropy_bits

H1_THRESHOLD = 0.40
H2_THRESHOLD = 5.0


def load_run(run_dir: Path) -> dict | None:
    db = run_dir / "m0_real.db"
    if not db.exists():
        return None
    con = sqlite3.connect(db)
    rows = con.execute(
        "SELECT run_id, node_id, parent_id, role, model_class, tok_in, tok_out,"
        " tool_id, wall_start, wall_end, is_synthetic FROM stf_records"
    ).fetchall()
    con.close()
    if any(r[10] for r in rows):
        raise SystemExit(
            f"{db} contains is_synthetic=1 records. A gate verdict must never be "
            "computed over synthetic data (CLAUDE.md rule 6)."
        )
    zeta = json.loads((run_dir / "zeta_measured.json").read_text()) if (run_dir / "zeta_measured.json").exists() else {}
    manifest = json.loads((run_dir / "manifest.json").read_text()) if (run_dir / "manifest.json").exists() else {}
    node = json.loads((run_dir / "node_info.json").read_text()) if (run_dir / "node_info.json").exists() else {}
    return {"dir": run_dir, "rows": rows, "zeta": zeta, "manifest": manifest, "node": node}


def structural_stats(rows: list) -> dict:
    """H1 inputs: per-role child-multiset entropy over the whole node set."""
    by_run = defaultdict(list)
    for r in rows:
        by_run[r[0]].append(r)

    child_counts_by_role = defaultdict(list)
    switch, edges = 0, 0
    demands, depths = [], []

    for _, recs in by_run.items():
        children = defaultdict(list)
        for r in recs:
            if r[2] is not None:
                children[r[2]].append(r)
        for r in recs:
            child_counts_by_role[r[3]].append(len(children.get(r[1], [])))
            for c in children.get(r[1], []):
                edges += 1
                if c[4] != r[4]:
                    switch += 1
            demands.append(r[5] + r[6])
        roots = [r[1] for r in recs if r[2] is None]
        depth_of = {r_id: 0 for r_id in roots}
        frontier = list(roots)
        while frontier:
            nxt = []
            for nid in frontier:
                for c in children.get(nid, []):
                    depth_of[c[1]] = depth_of[nid] + 1
                    nxt.append(c[1])
            frontier = nxt
        depths.extend(depth_of.values())

    per_role, n_high, n_total = {}, 0, 0
    for role, counts in sorted(child_counts_by_role.items()):
        h = shannon_entropy_bits(Counter(counts))
        per_role[role] = {"H_bits": round(h, 4), "n": len(counts),
                          "mean_children": round(float(np.mean(counts)), 4)}
        n_total += len(counts)
        if h > 1.0:
            n_high += len(counts)

    tail = hill_tail_index(np.array(demands, dtype=float), k_frac=0.1) if len(demands) > 10 else float("nan")
    return {
        "n_runs": len(by_run),
        "n_nodes": len(rows),
        "per_role": per_role,
        "frac_nodes_high_entropy": round(n_high / max(n_total, 1), 4),
        "model_switch_fraction": round(switch / max(edges, 1), 4),
        "residual_demand_tail_index": None if np.isnan(tail) else round(float(tail), 4),
        "heavy_tailed": None if np.isnan(tail) else bool(is_heavy_tailed(tail)),
        "depth_mean": round(float(np.mean(depths)), 3) if depths else None,
        "depth_max": int(max(depths)) if depths else None,
    }


def timing_stats(rows: list, zeta: dict) -> dict:
    """H2 inputs: p_bar per model class, joined against measured zeta.

    Tool nodes are excluded from the service-time population. They consume no
    model tokens, so counting them would pull p_bar down and inflate
    zeta/p_bar in the project's own favour -- the opposite of a conservative
    estimate.
    """
    model_nodes = [r for r in rows if r[7] is None]
    by_class = defaultdict(list)
    for r in model_nodes:
        by_class[r[4]].append(r[9] - r[8])

    out = {"n_model_nodes": len(model_nodes), "n_tool_nodes": len(rows) - len(model_nodes),
           "per_class": {}, "best_ratio": None}
    if not model_nodes:
        return out

    pooled = statistics.mean([t for ts in by_class.values() for t in ts])
    out["p_bar_pooled_s"] = round(pooled, 4)

    best = None
    for mc, times in sorted(by_class.items()):
        pbar = statistics.mean(times)
        z = zeta.get(mc, {}).get("load_to_healthy_s")
        ratio = (z / pbar) if (z is not None and pbar > 0) else None
        out["per_class"][mc] = {
            "n": len(times),
            "p_bar_s": round(pbar, 4),
            "p_bar_median_s": round(statistics.median(times), 4),
            # zeta is None, never 0, when it was not measured for this class.
            "zeta_s": z,
            "zeta_over_p_bar": None if ratio is None else round(ratio, 4),
        }
        if ratio is not None and (best is None or ratio > best):
            best = ratio
    out["best_ratio"] = None if best is None else round(best, 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--out", default="experiments/e0_plasticity")
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()

    runs = []
    for pattern in args.run_dirs:
        for d in sorted(Path().glob(pattern)) if any(c in pattern for c in "*?[") else [Path(pattern)]:
            if d.is_dir():
                r = load_run(d)
                if r:
                    runs.append(r)
    if not runs:
        raise SystemExit("no run directories with m0_real.db found")

    report = {"runs": [], "gate": {}}
    per_tier = {}

    for r in runs:
        tier = r["node"].get("tier") or r["manifest"].get("config", {}).get("tier") or r["dir"].name
        s = structural_stats(r["rows"])
        t = timing_stats(r["rows"], r["zeta"])
        entry = {
            "dir": str(r["dir"]).replace("\\", "/"),
            "tier": tier,
            "machine_type": r["node"].get("machine_type"),
            "gpu_layers_offloaded": r["node"].get("gpu_layers_offloaded"),
            "git_sha": r["manifest"].get("git_sha"),
            "n_tasks_attempted": r["manifest"].get("n_tasks_attempted"),
            "n_tasks_failed": r["manifest"].get("n_tasks_failed"),
            "structural": s,
            "timing": t,
        }
        report["runs"].append(entry)
        # Keyed by run DIRECTORY, not by tier. Several runs can share a tier
        # (two separate GPU sessions both report tier "cloud-gpu"), and a
        # tier-keyed dict silently kept whichever was processed last -- which
        # replaced a measured zeta/p_bar of 9.69 with an older 1.13 from the
        # same tier and flipped the reported verdict from PASS to FAIL.
        per_tier[entry["dir"]] = entry

    # H1 is pooled across every real node collected; H2 asks only whether SOME
    # tier reached the ratio, so it takes the max rather than an average -- an
    # average across tiers would let a slow tier mask a fast one.
    all_rows = [row for r in runs for row in r["rows"]]
    pooled_struct = structural_stats(all_rows)
    h1_value = pooled_struct["frac_nodes_high_entropy"]
    h1_pass = h1_value >= H1_THRESHOLD

    # H2 asks whether SOME tier reached the ratio, so the max over all runs is
    # the right reduction. Reported alongside the run and model class that
    # produced it, because a bare maximum invites the reader to assume it is
    # typical when zeta varies substantially between runs (THREATS #10).
    ratios = {k: e["timing"]["best_ratio"] for k, e in per_tier.items()
              if e["timing"]["best_ratio"] is not None}
    h2_value = max(ratios.values()) if ratios else None
    h2_key = max(ratios, key=ratios.get) if ratios else None
    h2_tier = per_tier[h2_key]["tier"] if h2_key else None
    h2_pass = (h2_value is not None) and (h2_value > H2_THRESHOLD)

    report["pooled_structural"] = pooled_struct
    report["gate"] = {
        "H1_threshold": H1_THRESHOLD,
        "H1_value": h1_value,
        "H1_pass": bool(h1_pass),
        "H2_threshold": H2_THRESHOLD,
        "H2_value": h2_value,
        "H2_best_tier": h2_tier,
        "H2_best_run": h2_key,
        "H2_all_ratios": {k: v for k, v in sorted(ratios.items(), key=lambda kv: -kv[1])},
        "H2_pass": bool(h2_pass),
        "GATE_PASS": bool(h1_pass and h2_pass),
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "m0_summary.json").write_text(json.dumps(report, indent=1))

    # ---- report -----------------------------------------------------------
    print("=" * 72)
    print("M0 PLASTICITY GATE -- REAL DATA")
    print("=" * 72)
    for e in report["runs"]:
        print(f"\n[{e['tier']}] {e['machine_type']}  ngl={e['gpu_layers_offloaded']}  "
              f"tasks {e['n_tasks_attempted']} attempted / {e['n_tasks_failed']} failed  "
              f"nodes={e['structural']['n_nodes']}")
        for role, v in e["structural"]["per_role"].items():
            print(f"    {role:11s} H={v['H_bits']:6.3f} bits  n={v['n']:4d}  mean_children={v['mean_children']:.2f}")
        print(f"    switch_fraction={e['structural']['model_switch_fraction']:.3f}  "
              f"depth_mean={e['structural']['depth_mean']}  depth_max={e['structural']['depth_max']}")
        for mc, v in e["timing"]["per_class"].items():
            z = "NOT MEASURED" if v["zeta_s"] is None else f"{v['zeta_s']:.2f}s"
            ratio = "NOT APPLICABLE" if v["zeta_over_p_bar"] is None else f"{v['zeta_over_p_bar']:.2f}"
            print(f"    {mc:32s} n={v['n']:4d} p_bar={v['p_bar_s']:7.2f}s zeta={z:>12s} zeta/p_bar={ratio}")

    g = report["gate"]
    print("\n" + "=" * 72)
    print("GATE VERDICT (conjunction of H1 and H2)")
    print("=" * 72)
    print(f"  H1  frac nodes with role H(v) > 1 bit : {g['H1_value']:.3f} >= {H1_THRESHOLD}  -> "
          f"{'PASS' if g['H1_pass'] else 'FAIL'}")
    if g["H2_value"] is None:
        print(f"  H2  best measured zeta/p_bar         : NOT MEASURED -> FAIL (cannot verify)")
    else:
        print(f"  H2  best measured zeta/p_bar         : {g['H2_value']:.3f} > {H2_THRESHOLD}  -> "
              f"{'PASS' if g['H2_pass'] else 'FAIL'}   (best tier: {g['H2_best_tier']})")
    print(f"\n  OVERALL: {'PASS' if g['GATE_PASS'] else 'FAIL'}")
    print(f"\n  wrote {out_dir / 'm0_summary.json'}")

    if not args.no_figure:
        try:
            make_figure(report, out_dir)
            print(f"  wrote {out_dir / 'fig_m0_gate.png'}")
        except Exception as e:  # noqa: BLE001
            print(f"  (figure skipped: {type(e).__name__}: {e})")


def make_figure(report: dict, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analysis.plotting import (  # noqa: E402
        ORACLE_GRAY, SERIES_BASELINE, SERIES_MITOSIS, STATUS_CRITICAL, STATUS_GOOD,
        apply_paper_style,
    )

    apply_paper_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    roles = list(report["pooled_structural"]["per_role"].items())
    names = [r[0] for r in roles]
    vals = [r[1]["H_bits"] for r in roles]
    colors = [SERIES_MITOSIS if v > 1.0 else ORACLE_GRAY for v in vals]
    ax1.bar(names, vals, color=colors)
    ax1.axhline(1.0, color=STATUS_CRITICAL, linestyle="--", linewidth=1.2)
    ax1.text(len(names) - 0.4, 1.05, "H(v) = 1 bit", color=STATUS_CRITICAL, fontsize=8, ha="right")
    g = report["gate"]
    ax1.set_ylabel("structural entropy H(v) [bits]")
    ax1.set_title(f"H1: {g['H1_value']:.1%} of nodes above 1 bit "
                  f"({'PASS' if g['H1_pass'] else 'FAIL'}, needs {H1_THRESHOLD:.0%})")
    ax1.tick_params(axis="x", rotation=30)

    labels, ratios = [], []
    for e in report["runs"]:
        for mc, v in e["timing"]["per_class"].items():
            if v["zeta_over_p_bar"] is not None:
                labels.append(f"{e['tier']}\n{mc.split('-instruct')[0]}")
                ratios.append(v["zeta_over_p_bar"])
    if ratios:
        bar_colors = [STATUS_GOOD if r > H2_THRESHOLD else SERIES_BASELINE for r in ratios]
        ax2.bar(range(len(ratios)), ratios, color=bar_colors)
        ax2.set_xticks(range(len(ratios)))
        ax2.set_xticklabels(labels, fontsize=7)
    ax2.axhline(H2_THRESHOLD, color=STATUS_CRITICAL, linestyle="--", linewidth=1.2)
    ax2.text(0.02, H2_THRESHOLD * 1.05, f"gate: {H2_THRESHOLD:g}", color=STATUS_CRITICAL,
             fontsize=8, transform=ax2.get_yaxis_transform())
    ax2.set_ylabel(r"measured $\zeta / \bar{p}$")
    h2v = "NOT MEASURED" if g["H2_value"] is None else f"{g['H2_value']:.2f}"
    ax2.set_title(f"H2: best {h2v} ({'PASS' if g['H2_pass'] else 'FAIL'})")

    fig.suptitle("M0 plasticity gate on real agent traces "
                 f"-- OVERALL {'PASS' if g['GATE_PASS'] else 'FAIL'}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_m0_gate.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
