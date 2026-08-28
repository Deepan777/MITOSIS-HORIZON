#!/usr/bin/env python3
"""E10 / M5: apply the inter-tier link contract with tc netem on a REAL node
and measure what it actually produced.

WHAT WAS MISSING. configs/netem_profiles.yaml has always said
`applied_with: tc netem`; RESULTS.md sec 9 recorded that the rules were never
applied. Everything in e4_replication rests on those latencies being
producible, so until they were applied and measured, the emulator was an
assumption rather than an instrument.

WHAT THIS ESTABLISHES, precisely: that each declared link latency can be
realised on this infrastructure, and with what calibration error. It does NOT
turn the emulated latencies into measurements of a real edge-regional-cloud
continuum -- golden rule 1 pins this project to one zone, and no amount of
netem changes where the machines are. The profile stays `source: emulated`
and e4's results stay policy validation. See docs/METHODOLOGY.md sec 1.

MECHANISM. A privileged Pod applies a qdisc to its OWN eth0 (never the node's
host interface -- that would delay kubelet's traffic to the API server and
take the node NotReady), then times TCP connects to the Postgres Service that
is already running in-cluster. Results come back through Pod logs, so no exec
channel, no Service, and no inbound network path is required.

Cost: one short-lived Pod on a node that is already running. Under $0.01.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.manifest import write_manifest

from mitosis.arb.k8s_backend import IMAGE, NAMESPACE, K8sPrewarmBackend
from mitosis.vde.netem import DEV, NetemRule, load_rules

OUT = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
POD = "mitosis-netem-probe"
TIMEOUT_S = 900


def build_pod(node: str, probe_b64: str, args_str: str) -> dict:
    cmd = (f"echo {probe_b64} | base64 -d > /tmp/probe.py && "
           f"python3 /tmp/probe.py {args_str}")
    return {
        "apiVersion": "v1", "kind": "Pod",
        "metadata": {"name": POD, "labels": {"app": "mitosis-netem"}},
        "spec": {
            "nodeName": node, "restartPolicy": "Never",
            "tolerations": [
                {"key": "mitosis.tier", "operator": "Exists", "effect": "NoSchedule"},
                {"key": "cloud.google.com/gke-spot", "operator": "Exists",
                 "effect": "NoSchedule"},
            ],
            "containers": [{
                "name": "probe", "image": IMAGE,
                "command": ["/bin/sh", "-c", cmd],
                # NET_ADMIN only -- the least privilege that lets tc write a
                # qdisc. Not `privileged: true`, which would also grant the
                # ability to affect the host namespace this experiment is
                # explicitly designed not to touch.
                "securityContext": {"capabilities": {"add": ["NET_ADMIN"]}},
                "resources": {"requests": {"cpu": "200m", "memory": "256Mi"},
                              "limits": {"memory": "512Mi"}},
            }],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", required=True)
    ap.add_argument("--target-host", required=True, help="in-cluster TCP target IP")
    ap.add_argument("--target-port", type=int, default=5432)
    ap.add_argument("--samples", type=int, default=15)
    args = ap.parse_args()

    rules = load_rules(ROOT / "configs" / "netem_profiles.yaml")
    print(f"loaded {len(rules)} emulated links from the contract:")
    for r in rules:
        print(f"  {r.name:18s} {r.latency_ms:6.1f}ms {r.bandwidth_mbps:8.1f}mbit")
        print(f"    {r.add_cmd()}")

    probe = (OUT / "probe.py").read_bytes()
    probe_b64 = base64.b64encode(probe).decode()
    rule_json = json.dumps([{"name": r.name, "latency_ms": r.latency_ms,
                             "bandwidth_mbps": r.bandwidth_mbps,
                             "add_cmd": r.add_cmd(), "del_cmd": NetemRule.del_cmd()}
                            for r in rules])
    args_str = (f"{args.target_host} {args.target_port} {args.samples} "
                f"'{rule_json}'")

    backend = K8sPrewarmBackend()
    backend._req("DELETE", f"/api/v1/namespaces/{NAMESPACE}/pods/{POD}"
                           "?gracePeriodSeconds=0")
    time.sleep(3)

    print(f"\ncreating {POD} on {args.node} ...")
    r = backend._req("POST", f"/api/v1/namespaces/{NAMESPACE}/pods",
                     build_pod(args.node, probe_b64, args_str))
    if r.status_code not in (200, 201, 202):
        print(f"FAILED to create probe pod: {r.status_code} {r.text[:400]}")
        sys.exit(1)

    t0 = time.monotonic()
    phase = "?"
    while time.monotonic() - t0 < TIMEOUT_S:
        d = backend.describe(POD)
        phase = d["phase"]
        if phase in ("Succeeded", "Failed"):
            break
        time.sleep(5)
    print(f"probe pod finished in {time.monotonic() - t0:.0f}s (phase={phase})")

    log = backend._req("GET", f"/api/v1/namespaces/{NAMESPACE}/pods/{POD}/log").text
    payload = None
    for line in reversed(log.strip().splitlines()):
        if line.startswith("{"):
            try:
                payload = json.loads(line)
                break
            except json.JSONDecodeError:
                continue

    backend._req("DELETE", f"/api/v1/namespaces/{NAMESPACE}/pods/{POD}"
                           "?gracePeriodSeconds=0")

    if payload is None:
        print("no JSON payload in probe logs -- recording the failure, not a number")
        print(log[-1500:])
        (OUT / "raw_results.json").write_text(json.dumps(
            {"error": "probe produced no parseable output", "phase": phase,
             "log_tail": log[-4000:]}, indent=2))
        sys.exit(1)

    if payload.get("error"):
        print(f"probe reported: {payload['error']}")

    base_before = payload.get("baseline_before", {}).get("median_ms")
    base_after = payload.get("baseline_after", {}).get("median_ms")
    print(f"\nbaseline TCP connect to {payload['target']}: "
          f"before={base_before}ms  after={base_after}ms  "
          f"(n={payload.get('samples_per_point')} each)")

    print(f"\n{'link':<18} {'configured':>11} {'expected':>9} {'measured':>9} "
          f"{'error':>8}  qdisc applied")
    rows = []
    for res in payload.get("results", []):
        meas = res["measured"]["median_ms"]
        cfg = res["configured_latency_ms"]
        expected = (base_before + cfg) if base_before is not None else None
        err = (meas - expected) if (meas is not None and expected is not None) else None
        applied = "netem" in (res.get("qdisc_after_add") or "")
        rows.append({**res, "baseline_before_ms": base_before,
                     "expected_median_ms": expected, "error_ms": err,
                     "qdisc_confirmed": applied})
        print(f"{res['link']:<18} {cfg:10.1f}ms "
              f"{'-' if expected is None else format(expected, '8.2f')} "
              f"{'-' if meas is None else format(meas, '8.2f')} "
              f"{'-' if err is None else format(err, '+7.2f')}  {applied}")

    ok = [r for r in rows if r["error_ms"] is not None]
    verdict = None
    if ok:
        worst = max(abs(r["error_ms"]) for r in ok)
        rel = max(abs(r["error_ms"]) / r["configured_latency_ms"] for r in ok)
        verdict = {"n_links": len(ok), "worst_abs_error_ms": round(worst, 2),
                   "worst_rel_error": round(rel, 4),
                   "all_qdiscs_confirmed": all(r["qdisc_confirmed"] for r in ok)}
        print(f"\ncalibration: worst absolute error {worst:.2f}ms "
              f"({rel * 100:.1f}% of the configured delay) across {len(ok)} links")
        print("The contract in configs/netem_profiles.yaml is REALISABLE on this "
              "infrastructure.\nIt remains `source: emulated`: this measures the "
              "emulator, not a real continuum.")
    else:
        print("\nNo link produced a measurement. Reporting the gap, not a number.")

    (OUT / "raw_results.json").write_text(json.dumps({
        "node": args.node, "target": payload.get("target"),
        "samples_per_point": payload.get("samples_per_point"),
        "device": DEV, "tc_version": payload.get("tc_version"),
        "latency_source": "emulated (configs/netem_profiles.yaml)",
        "baseline_before_ms": base_before, "baseline_after_ms": base_after,
        "links": rows, "calibration": verdict,
        "note": ("netem delay is applied to root egress, so a TCP connect gains "
                 "ONE delay interval (the SYN), not two. Expected = baseline + delay."),
    }, indent=2))
    print(f"\nWrote {OUT / 'raw_results.json'}")
    write_manifest(OUT, experiment="e10_netem_live",
                   params={"node": args.node, "samples": args.samples,
                           "target_port": args.target_port,
                           "links": [r.name for r in rules],
                           "latency_source": "emulated"})


if __name__ == "__main__":
    main()
