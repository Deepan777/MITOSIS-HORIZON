"""In-pod netem probe. Runs INSIDE the cluster; prints one JSON line to stdout.

Shipped into the Pod base64-encoded rather than baked into an image, so the
emulation contract can change without a rebuild and the probe that ran is
recoverable verbatim from the experiment's manifest.

Measures TCP connect time to a target that already exists in the cluster
(the Postgres Service), because a connect needs no application protocol and
no cooperating peer -- the kernel completes the handshake, so what is timed
is the network path and not a server's willingness to answer.

Reports the MEDIAN of n samples. Connect times on a shared node have a long
right tail from scheduling noise, and a mean would let one descheduled sample
dominate a calibration figure.
"""
from __future__ import annotations

import json
import socket
import statistics
import subprocess
import sys
import time

DEV = "eth0"


def connect_rtt_ms(host: str, port: int, timeout: float = 10.0) -> float | None:
    """One TCP connect, in milliseconds. None if it failed -- never a sentinel."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(timeout)
    t0 = time.perf_counter()
    try:
        s.connect((host, port))
    except OSError:
        return None
    finally:
        s.close()
    return (time.perf_counter() - t0) * 1000.0


def sample(host: str, port: int, n: int) -> dict:
    vals = [v for v in (connect_rtt_ms(host, port) for _ in range(n)) if v is not None]
    if not vals:
        return {"n_ok": 0, "median_ms": None, "min_ms": None, "max_ms": None}
    return {"n_ok": len(vals),
            "median_ms": round(statistics.median(vals), 3),
            "min_ms": round(min(vals), 3),
            "max_ms": round(max(vals), 3)}


def sh(cmd: str) -> tuple[int, str]:
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr).strip()


def main() -> None:
    host, port, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    rules = json.loads(sys.argv[4])

    out = {"target": f"{host}:{port}", "samples_per_point": n, "results": []}

    rc, msg = sh("apt-get update -qq && apt-get install -y -qq iproute2 >/dev/null 2>&1")
    rc2, tcver = sh("tc -V")
    out["tc_available"] = (rc2 == 0)
    out["tc_version"] = tcver
    if rc2 != 0:
        # Without tc there is nothing to measure. Say so and exit rather than
        # reporting baseline numbers that would look like a working emulator.
        out["error"] = f"tc unavailable (apt rc={rc}): {tcver}"
        print(json.dumps(out))
        return

    # Clear any pre-existing qdisc so a leftover rule cannot be mistaken for
    # this run's baseline.
    sh(f"tc qdisc del dev {DEV} root")
    out["baseline_before"] = sample(host, port, n)

    for r in rules:
        rc_add, add_msg = sh(r["add_cmd"])
        rc_show, show = sh(f"tc qdisc show dev {DEV}")
        meas = sample(host, port, n) if rc_add == 0 else {"n_ok": 0, "median_ms": None,
                                                          "min_ms": None, "max_ms": None}
        rc_del, _ = sh(r["del_cmd"])
        out["results"].append({
            "link": r["name"], "configured_latency_ms": r["latency_ms"],
            "configured_bandwidth_mbps": r["bandwidth_mbps"],
            "add_rc": rc_add, "add_msg": add_msg[:200],
            "qdisc_after_add": show[:300], "del_rc": rc_del,
            "measured": meas,
        })

    out["baseline_after"] = sample(host, port, n)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
