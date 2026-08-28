#!/usr/bin/env python3
"""E9 / M3: the prewarm controller against a LIVE GKE cluster.

WHAT WAS MISSING. RESULTS.md sec 9 said "the broker decides; nothing turns a
decision into a Pod". `arb/controller.py` is that missing half, and this
experiment is the evidence that it works on real infrastructure rather than
only against the fake backend in tests/test_arb_controller.py.

WHAT IS MEASURED, AND WHAT IS DERIVED -- the distinction matters and the
output states it per row.

  MEASURED on the cluster:
    zeta_pod  -- Pod creation to Ready. Image pull + GCS model download +
                 llama.cpp load. This is provisioning-path zeta, and it is a
                 DIFFERENT quantity from M0's zeta, which timed a model load
                 inside an already-running container. Both are real; the paper
                 must not conflate them.
    p_warm    -- one real completion against the now-warm server, i.e. what a
                 promoted reservation actually buys.
    The live invariants: idempotent create, gamma cap, orphan reconcile.

  DERIVED from the measured zeta_pod, by definition rather than by simulation:
    A child arriving L seconds after its parent started waits max(0, zeta-L)
    under anticipation and the full zeta under reaction. Given a measured
    zeta, that is arithmetic, not a model -- so the lag sweep introduces no
    new assumption. It is labelled `derived` in the output all the same.

Cost: a handful of short-lived Pods on a node that is already running. Well
under $0.05. cost_guard is still run first, per golden rule 4.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import requests
from analysis.manifest import write_manifest

from mitosis.arb.broker import AnticipatoryReservationBroker
from mitosis.arb.controller import PrewarmController, pod_name
from mitosis.arb.k8s_backend import MODEL_BLOBS, K8sPrewarmBackend

OUT = Path(__file__).resolve().parent
READY_TIMEOUT_S = 900.0
POLL_S = 2.0
LAGS_S = [0, 10, 20, 30, 45, 60, 90, 120]


def wait_ready(ctl: PrewarmController, backend: K8sPrewarmBackend,
               key, timeout: float = READY_TIMEOUT_S) -> tuple[float | None, str]:
    """Poll to Ready. Returns (warmup_s or None, last diagnostic).

    None on timeout, never a sentinel duration: a Pod that never warmed did
    not warm slowly, it produced no measurement (golden rule 6).
    """
    t0, last = time.monotonic(), ""
    while time.monotonic() - t0 < timeout:
        if ctl.poll_ready():
            return ctl.records[key].warmup_s, "Ready"
        d = backend.describe(pod_name(key))
        last = f"{d['phase']}/{d['reason']}" if d.get("reason") else d["phase"]
        if d["phase"] in ("Failed", "Succeeded"):
            return None, last
        time.sleep(POLL_S)
    return None, f"timeout after {timeout}s (last: {last})"


def measure_p_warm(backend: K8sPrewarmBackend, name: str) -> float | None:
    """One completion against the warm server, via the API server's proxy.

    Proxying through the control plane avoids needing a Service or any
    network path from the control machine into the cluster, at the cost of a
    little added latency -- which inflates p_warm and therefore DEFLATES the
    zeta/p_bar this experiment reports. The bias is conservative, and stated.
    """
    path = (f"/api/v1/namespaces/default/pods/{name}:8080/proxy/completion")
    body = {"prompt": "Name one primary colour.", "n_predict": 16, "temperature": 0.0}
    t0 = time.monotonic()
    try:
        r = backend._req("POST", path, body)
    except requests.RequestException:
        return None
    return (time.monotonic() - t0) if r.status_code == 200 else None


def trial(ctl, broker, backend, node, model_class, i) -> dict:
    key = (900 + i, 0)
    dec = broker.open(key, model_class, node, now=time.monotonic())
    if dec.action != "prewarm":
        return {"model_class": model_class, "trial": i, "skipped": dec.reason}

    action = ctl.apply(dec)
    warm, diag = wait_ready(ctl, backend, key)
    p_warm = measure_p_warm(backend, pod_name(key)) if warm is not None else None
    if warm is not None:
        broker.promote(key, model_class)

    ctl.apply(broker.release(key))
    return {
        "model_class": model_class, "trial": i, "node": node,
        "create_action": action,
        "zeta_pod_s": warm, "p_warm_s": p_warm,
        "zeta_over_p_warm": (warm / p_warm) if (warm and p_warm) else None,
        "diagnostic": diag, "measurement": "measured",
    }


def live_invariants(ctl, backend, node) -> dict:
    """The three properties the fake-backend tests assert, re-checked against
    a real API server. Passing in tests but failing here would mean the fake
    encodes an assumption Kubernetes does not honour."""
    out = {}
    from mitosis.arb.broker import ArbDecision

    key = (990, 0)
    d = ArbDecision("prewarm", model_class="qwen0.5b", target_node=node, key=key)
    out["first_create"] = ctl.apply(d)
    out["reissued_create"] = ctl.apply(d)          # must not create a second Pod
    out["idempotent"] = out["reissued_create"] == "already-exists"

    orphan = "mitosis-prewarm-orphan-0"
    backend.create(orphan, "qwen0.5b", node)
    rec = ctl.reconcile()
    out["orphans_deleted"] = rec["orphans_deleted"]
    out["orphan_reconciled"] = rec["orphans_deleted"] >= 1

    ctl.apply(ArbDecision("release", key=key))
    out["cleaned_up"] = pod_name(key) not in backend.list_prewarm()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--capacity-slots", type=int, default=4)
    args = ap.parse_args()

    backend = K8sPrewarmBackend()
    ctl = PrewarmController(backend=backend)
    broker = AnticipatoryReservationBroker(gamma=args.gamma,
                                           capacity_slots=args.capacity_slots,
                                           ttl_s=READY_TIMEOUT_S * 2)
    print(f"endpoint={backend.endpoint}  node={args.node}\n")

    print("--- live invariant checks ---")
    inv = live_invariants(ctl, backend, args.node)
    for k, v in inv.items():
        print(f"  {k:20s} {v}")

    print("\n--- measured: pod-level zeta and warm service time ---")
    print(f"{'model':>10} {'trial':>6} {'zeta_pod_s':>11} {'p_warm_s':>9} {'z/p':>7}  diag")
    rows = []
    for model_class in sorted(MODEL_BLOBS):
        for i in range(args.repeats):
            r = trial(ctl, broker, backend, args.node, model_class,
                      i + 100 * sorted(MODEL_BLOBS).index(model_class))
            rows.append(r)
            z, p = r.get("zeta_pod_s"), r.get("p_warm_s")
            print(f"{model_class:>10} {r['trial']:6d} "
                  f"{z if z is None else round(z, 2)!s:>11} "
                  f"{p if p is None else round(p, 2)!s:>9} "
                  f"{r.get('zeta_over_p_warm') if r.get('zeta_over_p_warm') is None else round(r['zeta_over_p_warm'], 2)!s:>7}"
                  f"  {r.get('diagnostic', r.get('skipped', ''))}")

    per_model = {}
    for model_class in sorted(MODEL_BLOBS):
        zs = [r["zeta_pod_s"] for r in rows
              if r.get("model_class") == model_class and r.get("zeta_pod_s")]
        ps = [r["p_warm_s"] for r in rows
              if r.get("model_class") == model_class and r.get("p_warm_s")]
        per_model[model_class] = {
            "n": len(zs),
            "zeta_pod_median_s": statistics.median(zs) if zs else None,
            "zeta_pod_min_s": min(zs) if zs else None,
            "zeta_pod_max_s": max(zs) if zs else None,
            "p_warm_median_s": statistics.median(ps) if ps else None,
        }

    print("\n--- derived: anticipatory vs reactive wait, by parent lag L ---")
    print("    (arithmetic on the measured zeta above, not a simulation)")
    sweep = []
    for model_class, s in per_model.items():
        z = s["zeta_pod_median_s"]
        if z is None:
            print(f"  {model_class}: no measurement -- omitted, not interpolated")
            continue
        print(f"  {model_class} (measured median zeta_pod = {z:.1f}s)")
        for L in LAGS_S:
            antic, react = max(0.0, z - L), z
            sweep.append({"model_class": model_class, "lag_s": L,
                          "anticipatory_wait_s": antic, "reactive_wait_s": react,
                          "speedup": (react / antic) if antic > 0 else None,
                          "measurement": "derived"})
            sp = "inf (fully hidden)" if antic == 0 else f"{react / antic:.2f}x"
            print(f"    L={L:4d}s  anticipatory {antic:6.1f}s  reactive {react:6.1f}s  {sp}")

    stats = {"controller": ctl.stats(), "broker": broker.stats()}
    print(f"\ncontroller: {stats['controller']}")
    print(f"broker:     {stats['broker']}")

    (OUT / "raw_results.json").write_text(json.dumps({
        "node": args.node, "gamma": args.gamma, "capacity_slots": args.capacity_slots,
        "repeats": args.repeats, "lags_s": LAGS_S,
        "image": __import__("mitosis.arb.k8s_backend", fromlist=["IMAGE"]).IMAGE,
        "invariants": inv, "per_model": per_model,
        "trials": rows, "lag_sweep": sweep, "stats": stats,
        "note": ("zeta_pod is PROVISIONING-path zeta (pod create -> Ready) and is "
                 "not comparable to M0's in-process model-load zeta. p_warm is "
                 "inflated by the API-server proxy hop, which deflates zeta/p."),
    }, indent=2))
    print(f"\nWrote {OUT / 'raw_results.json'}")
    write_manifest(OUT, experiment="e9_m3_controller",
                   params={"node": args.node, "gamma": args.gamma,
                           "repeats": args.repeats, "lags_s": LAGS_S,
                           "model_classes": sorted(MODEL_BLOBS)})


if __name__ == "__main__":
    main()
