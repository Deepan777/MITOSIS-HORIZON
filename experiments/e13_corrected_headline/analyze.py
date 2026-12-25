#!/usr/bin/env python3
"""Statistics of protocol Part A5/A6 from raw_results.csv.gz. Writes summary.json."""
from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
MEASURED = (0.25, 1.13, 9.69)
PAIRS = (("horizon", "reactive"), ("horizon", "clairvoyant"), ("horizon_fitted", "reactive"),
         ("horizon_fitted", "clairvoyant"), ("reactive_eft", "reactive"), ("horizon", "reactive_eft"),
         ("horizon_eft", "reactive_eft"), ("horizon_eft_fitted", "reactive_eft"))


def sign_p(wins: int, losses: int) -> float:
    n, k = wins + losses, min(wins, losses)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0


def holm(p: dict) -> dict:
    out, run = {}, 0.0
    for i, (k, v) in enumerate(sorted(p.items(), key=lambda kv: kv[1])):
        run = max(run, min(1.0, (len(p) - i) * v))
        out[k] = run
    return out


def paired(num: np.ndarray, den: np.ndarray) -> dict:
    """num / den > 1 means the policy in `den` is faster."""
    r = num / den
    boot = np.median(r[np.random.default_rng(0).integers(0, len(r), (10_000, len(r)))], axis=1)
    w, l = int((r > 1 + 1e-9).sum()), int((r < 1 - 1e-9).sum())
    return {"n": len(r), "median_ratio": float(np.median(r)),
            "ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
            "wins": w, "ties": len(r) - w - l, "losses": l, "p_raw": sign_p(w, l)}


def main() -> None:
    rows = list(csv.DictReader(gzip.open(OUT / "raw_results.csv.gz", "rt")))
    T, F = defaultdict(dict), defaultdict(lambda: defaultdict(dict))
    size = {}
    for r in rows:
        s, key = int(r["seed"]), (r["policy"] + (f"@{r['gamma']}" if r["policy"] == "sweep_gamma" else ""), float(r["rho"]))
        size[s] = int(r["n_tasks"])
        T[key][s] = float(r["makespan"])
        for f, v in r.items():
            if f not in ("seed", "rho", "policy", "gamma", "fixed_point"):
                F[key][f][s] = float(v)
    rhos = sorted({k[1] for k in T})
    samples = {"original_9": [s for s in range(10) if size[s] >= 4]}
    for th in (0, 4, 8, 16):
        samples[f"seeds0-199_min{th}"] = [s for s in sorted(size) if size[s] >= th]
    col = lambda p, rho, S: np.array([T[p, rho][s] for s in S])
    out = {}
    for name, S in samples.items():
        o = out[name] = {"n_workflows": len(S), "speedup_of_medians": {}, "paired": {}}
        for (p, rho) in sorted(T):
            o["speedup_of_medians"].setdefault(p, {})[rho] = float(
                np.median(col("reactive", rho, S)) / np.median(col(p, rho, S)))
        for a, b in PAIRS:
            res = {rho: paired(col(b, rho, S), col(a, rho, S)) for rho in rhos}
            for rho, p in holm({x: res[x]["p_raw"] for x in MEASURED}).items():
                res[rho]["p_holm"] = p
            o["paired"][f"{a}_vs_{b}"] = res
    main_s = samples["seeds0-199_min4"]
    out["accounting_mean_per_workflow"] = {
        f"{p}|{rho}": {f: round(float(np.mean([v[s] for s in main_s])), 3) for f, v in F[p, rho].items()}
        for (p, rho) in sorted(T)}
    out["clairvoyant_fixed_point"] = sum(r["fixed_point"] == "True" for r in rows) / sum(
        r["policy"] == "clairvoyant" for r in rows)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))

    for name in ("original_9", "seeds0-199_min4"):
        o = out[name]
        print(f"\n== {name}: {o['n_workflows']} workflows. Speedup over reactive, ratio of medians")
        print(f"{'':22s}" + "".join(f"{r:>8}" for r in rhos))
        for p, d in o["speedup_of_medians"].items():
            print(f"{p:22s}" + "".join(f"{d[r]:8.2f}" if r in d else " " * 8 for r in rhos))
        for c, d in o["paired"].items():
            print(c)
            for r in rhos:
                x = d[r]
                print(f"   rho {r:5}: {x['median_ratio']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}] "
                      f"{x['wins']}/{x['ties']}/{x['losses']} W/T/L p={x['p_raw']:.2g}"
                      + (f" Holm={x['p_holm']:.2g}" if "p_holm" in x else ""))
    print("\nexclusion thresholds, horizon speedup / vs clairvoyant paired")
    for n, o in out.items():
        if isinstance(o, dict) and "paired" in o:
            print(f"  {n:20s} n={o['n_workflows']:3d}", {r: (round(o['speedup_of_medians']['horizon'][r], 2),
                  round(o['paired']['horizon_vs_clairvoyant'][r]['median_ratio'], 3)) for r in MEASURED})
    print("clairvoyant runs at a fixed point:", out["clairvoyant_fixed_point"])
    keep = ("cold_loads", "setup_exposed_s", "setup_work_s", "n_opened", "n_spec_loads", "n_promoted", "n_expired",
            "n_refused_cap", "n_wasted_loads", "n_displacements", "blocked_s", "hidden_s", "reload_s")
    for rho in (1.13, 9.69):
        print(f"\nmean per workflow, rho {rho}\n{'':22s}" + "".join(f"{k[:11]:>12}" for k in keep))
        for k, d in out["accounting_mean_per_workflow"].items():
            if k.endswith(f"|{rho}"):
                print(f"{k.split('|')[0]:22s}" + "".join(f"{d[f]:12.1f}" for f in keep))


if __name__ == "__main__":
    main()
