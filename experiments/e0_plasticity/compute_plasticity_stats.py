"""Computes the M0 gate statistics from an STF store: per-role child-multiset
entropy, depth/branching distributions, residual-work tail index, and the
model-switch fraction that drives zeta/p_bar. Works identically whether the
store holds real or synthetic data -- the CALLER decides which via
--include-synthetic, and the report is stamped accordingly so a synthetic
run can never be mistaken for a real gate verdict.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np

from mitosis.model.entropy import hill_tail_index, is_heavy_tailed, shannon_entropy_bits
from mitosis.stf.local_store import LocalSTFStore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("db_path")
    ap.add_argument("--include-synthetic", action="store_true",
                     help="Required to analyse a synthetic pipeline-test corpus. "
                          "Omitting this on a real corpus is the SAFE default.")
    args = ap.parse_args()

    store = LocalSTFStore(args.db_path)
    records = store.read_all(include_synthetic=args.include_synthetic)
    store.close()

    if not records:
        print("No records found (or all records were synthetic and --include-synthetic was omitted).")
        return

    by_run: dict[str, list] = defaultdict(list)
    for r in records:
        by_run[r.run_id].append(r)

    child_counts_by_role: dict[str, list[int]] = defaultdict(list)
    switch_count, total_edges = 0, 0
    demands = []
    depths = []

    for run_id, recs in by_run.items():
        by_id = {r.node_id: r for r in recs}
        children: dict[int, list] = defaultdict(list)
        for r in recs:
            if r.parent_id is not None:
                children[r.parent_id].append(r)
        for r in recs:
            n_children = len(children.get(r.node_id, []))
            child_counts_by_role[r.role].append(n_children)
            for c in children.get(r.node_id, []):
                total_edges += 1
                if c.model_class != r.model_class:
                    switch_count += 1
            demands.append(r.tok_in + r.tok_out)
        # depth via BFS from roots (parent_id is None)
        roots = [r.node_id for r in recs if r.parent_id is None]
        depth_of = {r_id: 0 for r_id in roots}
        frontier = list(roots)
        while frontier:
            nxt = []
            for nid in frontier:
                for c in children.get(nid, []):
                    depth_of[c.node_id] = depth_of[nid] + 1
                    nxt.append(c.node_id)
            frontier = nxt
        depths.extend(depth_of.values())

    print(f"{'SYNTHETIC PIPELINE-TEST' if args.include_synthetic else 'REAL'} corpus: "
          f"{len(by_run)} runs, {len(records)} nodes")
    print()
    print("--- Per-role child-multiset entropy H(v) [bits] ---")
    n_high_entropy, n_total_roles = 0, 0
    for role, counts in sorted(child_counts_by_role.items()):
        h = shannon_entropy_bits(Counter(counts))
        n_total_roles += len(counts)
        if h > 1.0:
            n_high_entropy += len(counts)
        print(f"  {role:12s}  H={h:.3f} bits  (n={len(counts)}, mean children={np.mean(counts):.2f})")

    frac_high_entropy = n_high_entropy / max(n_total_roles, 1)
    print(f"\nFraction of nodes with role-level H(v) > 1 bit: {frac_high_entropy:.3f}  (H1 threshold: 0.40)")

    tail = hill_tail_index(np.array(demands, dtype=float), k_frac=0.1)
    print(f"\nResidual-demand (tok_in+tok_out) Hill tail index: {tail:.3f}  "
          f"(heavy-tailed if < 2.0: {is_heavy_tailed(tail)})")

    print(f"\nDepth distribution: mean={np.mean(depths):.2f} p50={np.median(depths):.0f} "
          f"p99={np.percentile(depths,99):.0f} max={max(depths)}")

    switch_frac = switch_count / max(total_edges, 1)
    print(f"\nFraction of edges where child model_class != parent model_class: {switch_frac:.3f}")
    print("(this fraction, combined with measured zeta per model pair, is what sets the")
    print(" realised zeta/p_bar a structure-oblivious scheduler experiences -- see e1_zeta_sweep)")

    print("\n--- GATE VERDICT ---")
    if args.include_synthetic:
        print("NOT APPLICABLE: this corpus is synthetic pipeline-test data.")
        print("Re-run this script against a REAL corpus (default: --include-synthetic omitted)")
        print("collected from real agent frameworks on GCP before treating any verdict as real.")
    else:
        passed = frac_high_entropy >= 0.40
        print(f"H1 (>=40% of nodes have H(v) > 1 bit): {'PASS' if passed else 'FAIL'} ({frac_high_entropy:.1%})")


if __name__ == "__main__":
    main()
