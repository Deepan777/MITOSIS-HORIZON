#!/usr/bin/env python3
"""Every chain of X2 against the one-level bound computed from its own service times."""
import sys
sys.argv = sys.argv[:1]
import importlib.util
from pathlib import Path

_s = importlib.util.spec_from_file_location("suite", Path(__file__).with_name("run.py"))
S = importlib.util.module_from_spec(_s)
_s.loader.exec_module(S)
import summarise as A
import numpy as np

S.L = S.Learned.__new__(S.Learned)


def main():
    with S.ProcessPoolExecutor(1) as ex:
        S.L.all_services = np.concatenate([np.array(v) for v in S.train_generated(ex)[2].values()])
    d, worst = A.read("chains"), 0.0
    piv = d.pivot_table(index=["wf", "rho", "service"], columns="policy", values="makespan")
    for seed in S.SEEDS[:200]:
        rng = np.random.default_rng(seed)
        seq = [int(rng.integers(3))]
        for _ in range(11):
            seq.append(int(rng.choice([c for c in range(3) if c != seq[-1]])) if rng.random() < 0.65 else seq[-1])
        for service in ("generator", "constant"):
            s = rng.choice(S.L.all_services, 12) if service == "generator" else np.full(12, S.P_BAR)
            for rho in S.RHO13:
                z = rho * S.P_BAR
                T = {i: S.Task(i, i - 1 if i else None, f"model-{c}", float(s[i]), (i + 1,) if i < 11 else ()) for i, c in enumerate(seq)}
                sim = S.Simulator(T, zeta=z, p_bar=S.P_BAR, n_nodes=1, residency=2, slots=1, placement="eft")
                sim.run()
                hot = [i for i in range(1, 12) if sim.trace[i]["cold"]]      # loads that really happen
                # one level of look-ahead: a load for task i can overlap task i-1 only
                low = z + s.sum() + sum(max(0.0, z - s[i - 1]) for i in hot)
                bound = (z + s.sum() + len(hot) * z) / low
                worst = max(worst, piv.reactive[seed, rho, service] / piv.horizon[seed, rho, service] / bound)
    print("largest measured gain divided by the chain's own bound:", round(worst, 6))


if __name__ == "__main__":
    main()
