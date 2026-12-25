#!/usr/bin/env python3
"""Protocol B9: predictions with loads that slow each other.
Usage: shared_run.py live RESULTS_DIR STAGE ...   re-predict every live run (writes shared_<stage>.json)
       shared_run.py confirm OUTDIR [WORKERS]     the confirmation set of e15 (writes shared_confirm.csv.gz)
       shared_run.py regime OUTDIR [WORKERS]      the regime map of e15 (writes shared_regime.csv.gz)"""
import csv
import gzip
import importlib.util
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "e15_revision_suite"), str(HERE.parents[1] / "src")]
import mitosis.sim.residency_engine as engine
from shared import A, B, Shared


if len(sys.argv) > 1 and sys.argv[1] in ("confirm", "regime"):        # e15's run.py; loaded by path because e13 has a run.py too
    spec = importlib.util.spec_from_file_location("e15run", HERE.parent / "e15_revision_suite/run.py")
    sys.modules["e15run"] = e15 = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(HERE.parent / "e13_corrected_headline"))
    spec.loader.exec_module(e15)


def driver_module(config):
    """The live driver itself, so that every policy is set up by the code that ran."""
    sys.modules["residency_engine"] = engine
    src = (HERE / "driver.py").read_text(encoding="utf-8").replace('json.load(open("/code/config.json"))', "__config__")
    ns = {"__config__": config, "__name__": "driver"}
    exec(compile(src, "driver.py", "exec"), ns)
    return ns


def live(res, stage):
    cfg = json.loads((HERE / ("large.json" if stage == "large" else "main.json")).read_text(encoding="utf-8"))
    D, got = driver_module(cfg | {"image": ""}), {}

    class NotRun:
        def __init__(self, *a, **k):
            self.m, self.pods, self.log, self.t0 = engine.Metrics(), [], {}, 0.0

        def run(self):
            pass

        def _clock(self):
            return 0.0
    D["Live"], D["clear_models"], D["print"] = NotRun, lambda: None, lambda *a, **k: None
    wfs = {w["name"]: w for w in json.loads((HERE / "workloads.json").read_text(encoding="utf-8"))}
    ren = cfg.get("rename", {})
    for w in wfs.values():
        for t in w["tasks"]:
            t["m"] = ren.get(t["m"], t["m"])
        w["pred"] = {k: [ren.get(m, m) for m in v] for k, v in w["pred"].items()}
        w["q"] = {k: [(ren.get(m, m), q) for m, q in v] for k, v in w["q"].items()}
        w["share"] = {ren.get(m, m): x for m, x in w["share"].items()}
        w["warm"] = [ren.get(m, m) for m in w["warm"]]
    cal = json.load(open(res / ("calibration_large.json" if stage == "large" else "calibration.json")))["classes"]
    cal |= {a: cal[m] for a, m in cfg.get("alias", {}).items()}
    for s in cfg["stages"]:
        for level in s.get("levels", ()):
            for draw in range(s["draws"]):
                w = D["merged"]({k: v for k, v in wfs.items() if k[0] in "RG"}, level, draw)
                wfs[w["name"]] = w
    runs = {}
    for line in open(res / f"{stage}.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if not r["error"]:
            runs.setdefault(r["key"], r)

    class E:                                              # what the driver sees as its engine
        Task, heapq = engine.Task, engine.heapq
    D["re_"], D["emit"] = E, lambda name, row: got.__setitem__(row["key"], row["predicted"]["makespan"])
    out = []
    for a, b, col in ((0.0, 0.0, "check"), (A, B, "shared")):
        E.Simulator = partial(Shared, a=a, b=b)
        for key, r in runs.items():
            D["run_one"](key, wfs[r["wf"]], r["rho"], r["policy"], ["a", "b", "c"], cal, "")
        for i, (key, r) in enumerate(runs.items()):
            if col == "check":
                assert abs(got[key] - r["predicted"]["makespan"]) < 1e-6, (key, got[key], r["predicted"]["makespan"])
                out.append({"key": key, "wf": r["wf"], "rho": r["rho"], "policy": r["policy"], "measured": r["measured"]["makespan"], "predicted": got[key]})
            else:
                out[i]["shared"] = got[key]
    d = pd.DataFrame(out)
    S = {"a": A, "b": B, "runs": len(d), "reproduces_original_with_a_b_0": True}
    for c in ("predicted", "shared"):
        r = d.measured / d[c]
        S[c] = {"median": r.median(), "q05": r.quantile(.05), "q95": r.quantile(.95), "corr_log": float(np.corrcoef(np.log(d.measured), np.log(d[c]))[0, 1])}
    print(f"\n== {stage}", {k: v if not isinstance(v, dict) else {a: round(b, 3) for a, b in v.items()} for k, v in S.items()})
    S["gain"] = {}
    for rho, g in d.groupby("rho"):
        P = {c: g.pivot_table(index="wf", columns="policy", values=c, aggfunc="median").dropna() for c in ("measured", "predicted", "shared")}
        for p in P["measured"]:
            if p != "reactive_eft":
                S["gain"][f"{p}|{rho}"] = v = {c: float((x.reactive_eft / x[p]).median()) for c, x in P.items()}
                print(f"  rho {rho} {p:14s}", {k: round(x, 3) for k, x in v.items()})
    (res / f"shared_{stage}.json").write_text(json.dumps(S, indent=1, default=float))


def start(learned):
    e15.simulate = lambda T, **kw: Shared(T, **kw).run()
    e15.init(learned)


def seed_rows(seed):
    return e15.confirm_seed(seed)


def confirm(out, workers):
    import summarise as S
    from analysis.manifest import write_manifest
    with ProcessPoolExecutor(workers) as ex:
        learned = e15.Learned(*e15.train_generated(ex))
    with ProcessPoolExecutor(workers, initializer=start, initargs=(learned,)) as ex:
        rows = [r for rs in ex.map(seed_rows, range(21_000, 21_400), chunksize=5) for r in rs]
    with gzip.open(out / "shared_confirm.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    d = pd.DataFrame(rows)
    d, res = d[d.n_tasks >= 4], {}
    for rho, g in d.groupby("rho"):
        P = g.pivot(index="wf", columns="policy", values="makespan")
        for p in P:
            if p != "reactive":
                res[f"{p}|{rho}"] = a = S.paired(P.reactive, P[p])
                print("rho", rho, p, S.fmt(a))
        res[f"cost_vs_warm|{rho}"] = a = S.paired(P.warm_pool, P.cost_marginal)
        print("rho", rho, "cost test vs warm pool", S.fmt(a))
    (out / "shared_confirm.json").write_text(json.dumps(res, indent=1, default=float))
    write_manifest(out, experiment="e14_shared_loading", filename="manifest_shared_confirm.json", params={"a": A, "b": B, "seeds": [21_000, 21_399], "rows": len(rows)})


def regime_rows(a):
    e15.simulate = lambda T, **kw: Shared(T, **kw).run()
    return e15.regime_cell(a)


def regime(out, workers):
    from analysis.manifest import write_manifest
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for rs in ex.map(regime_rows, [(k, e) for k in (24, 12, 8, 6, 4, 3) for e in (0.0, .35)]) for r in rs]
    with gzip.open(out / "shared_regime.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    write_manifest(out, experiment="e14_shared_loading", filename="manifest_shared_regime.json", params={"a": A, "b": B, "seeds": [21_000, 21_099], "rows": len(rows)})


if __name__ == "__main__":
    if sys.argv[1] == "live":
        for st in sys.argv[3:]:
            live(Path(sys.argv[2]), st)
    else:
        {"confirm": confirm, "regime": regime}[sys.argv[1]](Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 3)
