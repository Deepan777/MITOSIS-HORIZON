#!/usr/bin/env python3
"""E5: canonicalisation barriers and the sigma-radius coupling (Definition 4 /
M4.1).

THREATS_TO_VALIDITY #4 said this experiment could not be run: `semantic_key.py`
was exact-match, so near-duplicate executions never collided and the
sigma-radius property had nothing to demonstrate. `scl/lsh_key.py` supplies
the SimHash keyer that was missing, and this measures what it buys and what
it costs.

THE TRADE-OFF BEING MEASURED. A semantic key has two failure directions:

  UNDER-collision -- two sigma-equivalent executions get different keys, so a
    retry re-executes work that was already done. Exact-match keys do this on
    essentially every floating-point difference. Cost: wasted work.
  OVER-collision -- two genuinely different executions share a key, so one is
    silently substituted for the other. Cost: WRONG RESULTS.

These are not symmetric. Wasted work is a performance problem; a wrong
substitution is a correctness violation. So the useful operating point is the
one that maximises dedup subject to a near-zero over-collision rate, and this
experiment reports both rather than a single "accuracy".

Pure simulation, $0.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from analysis.manifest import write_manifest

from mitosis.scl.lsh_key import SimHashKeyer
from mitosis.scl.semantic_key import semantic_key

OUT = Path(__file__).resolve().parent
DIM = 16
N_PAIRS = 400
SEEDS = list(range(5))
# Angular separations to probe, in radians. SIGMA is the equivalence radius:
# pairs closer than this SHOULD collide, pairs beyond it should not.
SIGMA_RAD = 0.05
ANGLES = [0.0, 0.01, 0.03, SIGMA_RAD, 0.1, 0.3, 0.8, 1.5]
BIT_WIDTHS = [16, 32, 64, 128]


def rotate(v: np.ndarray, angle: float, rng: np.random.Generator) -> np.ndarray:
    """Rotate v by `angle` in a random plane containing it, so the angular
    separation is exactly controlled rather than approximated by adding noise.
    """
    u = rng.normal(size=v.size)
    u -= u.dot(v) / v.dot(v) * v          # component orthogonal to v
    u /= np.linalg.norm(u)
    return np.cos(angle) * (v / np.linalg.norm(v)) + np.sin(angle) * u


def main() -> None:
    rows = []
    for n_bits in BIT_WIDTHS:
        keyer = SimHashKeyer(n_bits=n_bits, seed=0)
        for angle in ANGLES:
            collisions, exact_collisions, probs = 0, 0, []
            for seed in SEEDS:
                rng = np.random.default_rng(seed * 1000 + int(angle * 1e4) + n_bits)
                for _ in range(N_PAIRS // len(SEEDS)):
                    a = rng.normal(size=DIM)
                    b = rotate(a, angle, rng)
                    if keyer.key("coder", a) == keyer.key("coder", b):
                        collisions += 1
                    # The exact-match baseline: identical only if bit-identical.
                    if semantic_key("coder", a.tolist()) == semantic_key("coder", b.tolist()):
                        exact_collisions += 1
                    probs.append(keyer.collision_probability(a, b))

            n = (N_PAIRS // len(SEEDS)) * len(SEEDS)
            within_sigma = angle <= SIGMA_RAD
            rows.append({
                "n_bits": n_bits, "angle_rad": angle, "n_pairs": n,
                "within_sigma": within_sigma,
                "simhash_collision_rate": round(collisions / n, 4),
                "exact_match_collision_rate": round(exact_collisions / n, 4),
                "predicted_collision_prob": round(float(np.mean(probs)), 4),
                # Names the failure direction explicitly so a reader cannot
                # mistake a desirable collision for an undesirable one.
                "failure_mode": ("under_collision" if within_sigma else "over_collision"),
            })

    print(f"{'bits':>5} {'angle':>7} {'within_s':>9} {'simhash':>9} {'exact':>7} {'predicted':>10}")
    for r in rows:
        print(f"{r['n_bits']:5d} {r['angle_rad']:7.3f} {str(r['within_sigma']):>9} "
              f"{r['simhash_collision_rate']:9.3f} {r['exact_match_collision_rate']:7.3f} "
              f"{r['predicted_collision_prob']:10.4f}")

    # Headline: at the sigma radius, how much dedup does LSH recover that
    # exact-match structurally cannot?
    print("\n--- dedup recovered within sigma (LSH vs exact-match) ---")
    for n_bits in BIT_WIDTHS:
        inside = [r for r in rows if r["n_bits"] == n_bits and r["within_sigma"]]
        outside = [r for r in rows if r["n_bits"] == n_bits and not r["within_sigma"]]
        din = float(np.mean([r["simhash_collision_rate"] for r in inside]))
        dex = float(np.mean([r["exact_match_collision_rate"] for r in inside]))
        dout = float(np.mean([r["simhash_collision_rate"] for r in outside]))
        print(f"  n_bits={n_bits:4d}  dedup within sigma: LSH {din:.3f} vs exact {dex:.3f}   "
              f"| over-collision beyond sigma: {dout:.3f}")

    (OUT / "raw_results.json").write_text(json.dumps({
        "dim": DIM, "sigma_rad": SIGMA_RAD, "angles": ANGLES, "bit_widths": BIT_WIDTHS,
        "n_pairs_per_cell": N_PAIRS, "seeds": SEEDS, "rows": rows,
    }, indent=2))
    print(f"\nWrote {len(rows)} rows to {OUT / 'raw_results.json'}")
    write_manifest(OUT, experiment="e5_drift_barriers",
                   params={"dim": DIM, "sigma_rad": SIGMA_RAD, "angles": ANGLES,
                           "bit_widths": BIT_WIDTHS, "seeds": SEEDS})


if __name__ == "__main__":
    main()
