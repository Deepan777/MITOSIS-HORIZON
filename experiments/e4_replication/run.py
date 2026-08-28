#!/usr/bin/env python3
"""E4: VDE cross-tier replica placement (M5).

Measures what replica budget buys in worst-case and mean read latency across
the continuum, and which tiers a latency-optimal policy actually selects.

EVERY LATENCY HERE IS EMULATED. configs/netem_profiles.yaml declares
`source: emulated`, `vde/placement.py` refuses to load a profile claiming
otherwise, and docs/METHODOLOGY.md sec 1 explains why: golden rule 1 pins this
project to one zone where real node-to-node latency is ~0.1ms, three orders of
magnitude below a real continuum. This experiment therefore validates POLICY
(which tiers get chosen, and how the budget/latency curve bends), never
absolute latency on real hardware.

Reported for BOTH objectives, because they disagree: a read-weighted mean can
look excellent while one tier sits stranded at the far end of the worst link,
and tail latency is what a user experiences.

Pure simulation, $0.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.manifest import write_manifest

from mitosis.vde.placement import LinkTable, ReplicaPlacement

OUT = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
TIERS = ("edge", "regional", "cloud")

# Read-mix scenarios. Which tier issues most reads changes the mean-optimal
# placement but not the worst-case-optimal one, and showing both is how the
# experiment demonstrates that the objectives are genuinely different.
SCENARIOS = {
    "edge_heavy": {"edge": 0.80, "regional": 0.15, "cloud": 0.05},
    "balanced": {"edge": 0.34, "regional": 0.33, "cloud": 0.33},
    "cloud_heavy": {"edge": 0.05, "regional": 0.15, "cloud": 0.80},
}


def main() -> None:
    links = LinkTable.from_yaml(ROOT / "configs" / "netem_profiles.yaml")
    rows = []

    for scenario, weights in SCENARIOS.items():
        for budget in (1, 2, 3):
            for objective in ("worst", "mean"):
                p = ReplicaPlacement(tiers=TIERS, read_weights=weights,
                                     links=links, budget=budget)
                r = p.choose(objective=objective)
                rows.append({
                    "scenario": scenario, "read_weights": weights, "budget": budget,
                    "objective": objective, "chosen": r["chosen"],
                    "n_replicas": len(r["chosen"]),
                    "worst_read_ms": r["worst_read_ms"], "mean_read_ms": r["mean_read_ms"],
                    "latency_source": r["latency_source"],
                })

    print(f"{'scenario':<12} {'budget':>6} {'obj':>6} {'chosen':<28} "
          f"{'worst_ms':>9} {'mean_ms':>8}")
    for r in rows:
        print(f"{r['scenario']:<12} {r['budget']:6d} {r['objective']:>6} "
              f"{','.join(r['chosen']):<28} {r['worst_read_ms']:9.2f} {r['mean_read_ms']:8.2f}")

    print("\n--- marginal value of each additional replica (worst-case objective) ---")
    for scenario in SCENARIOS:
        sel = sorted([r for r in rows if r["scenario"] == scenario and r["objective"] == "worst"],
                     key=lambda r: r["budget"])
        base = sel[0]["worst_read_ms"]
        line = "  ".join(f"b={r['budget']}:{r['worst_read_ms']:6.2f}ms "
                         f"({base / max(r['worst_read_ms'], 1e-9):5.1f}x)" for r in sel)
        print(f"  {scenario:<12} {line}")

    print("\n--- where the two objectives disagree ---")
    disagree = 0
    for scenario in SCENARIOS:
        for budget in (1, 2, 3):
            w = next(r for r in rows if r["scenario"] == scenario
                     and r["budget"] == budget and r["objective"] == "worst")
            m = next(r for r in rows if r["scenario"] == scenario
                     and r["budget"] == budget and r["objective"] == "mean")
            if w["chosen"] != m["chosen"]:
                disagree += 1
                print(f"  {scenario:<12} budget={budget}  worst->{w['chosen']}  mean->{m['chosen']}")
    if not disagree:
        print("  (none)")

    (OUT / "raw_results.json").write_text(json.dumps({
        "tiers": list(TIERS), "scenarios": SCENARIOS,
        "latency_source": "emulated (configs/netem_profiles.yaml)",
        "rows": rows,
    }, indent=2))
    print(f"\nWrote {len(rows)} rows to {OUT / 'raw_results.json'}")
    write_manifest(OUT, experiment="e4_replication",
                   params={"tiers": list(TIERS), "scenarios": list(SCENARIOS),
                           "budgets": [1, 2, 3], "latency_source": "emulated"})


if __name__ == "__main__":
    main()
