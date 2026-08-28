"""tc netem rule generation from the inter-tier link contract (M5).

WHAT THIS CLOSES. configs/netem_profiles.yaml has always declared
`applied_with: tc netem`, and RESULTS.md sec 9 recorded the gap honestly:
"rules specified, never applied to a node". This module turns a declared link
into the exact tc command that realises it, and experiments/e10_netem_live
runs those commands on a real node and measures what actually happened.

WHY THAT MATTERS MORE THAN IT SOUNDS. Emulated latency is the single largest
threat to the VDE results (THREATS #6): every number in e4_replication rests
on the assumption that a 25ms metro hop CAN be produced faithfully. Until the
rules are applied and the resulting RTT measured, that is an assumption about
the emulator, not a property of it. Measuring it converts an unverified
assumption into a calibration figure with a stated error.

WHERE THE RULE IS APPLIED, AND WHY NOT THE NODE. netem here shapes a POD's own
eth0 inside its network namespace, never the node's host interface. Shaping
the host interface on a GKE node would delay kubelet's own traffic to the API
server, which presents as node NotReady -- i.e. the experiment would take the
node down and record the result as latency. A pod-local qdisc is the same
mechanism with a blast radius of one pod.

DIRECTION. netem `delay` applied to root egress delays outbound packets only.
A TCP connect therefore gains ONE delay interval (the SYN), not two: expected
connect RTT is baseline + delay, not baseline + 2*delay. Getting this backwards
would make a correct emulator look 2x miscalibrated.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

DEV = "eth0"


@dataclass(frozen=True)
class NetemRule:
    """One realisable link emulation."""

    a: str
    b: str
    latency_ms: float
    bandwidth_mbps: float
    source: str

    @property
    def name(self) -> str:
        return f"{self.a}-{self.b}"

    def add_cmd(self, dev: str = DEV) -> str:
        """`tc qdisc add` for this link.

        Bandwidth is expressed with netem's own `rate`, not a separate tbf
        qdisc, so one qdisc carries both properties and there is no ordering
        question between them to get wrong.
        """
        return (f"tc qdisc add dev {dev} root netem "
                f"delay {self.latency_ms}ms rate {self.bandwidth_mbps}mbit")

    @staticmethod
    def del_cmd(dev: str = DEV) -> str:
        return f"tc qdisc del dev {dev} root"

    def expected_connect_rtt_ms(self, baseline_ms: float) -> float:
        """Predicted TCP connect time under this rule. See DIRECTION above."""
        return baseline_ms + self.latency_ms


def load_rules(path: str | Path) -> list[NetemRule]:
    """Read the link contract. Refuses any profile not marked emulated.

    Same guard as vde/placement.py's LinkTable, for the same reason: a file
    claiming `source: measured` would silently license the paper to describe
    these latencies as measurements of a real continuum, which they are not.
    """
    doc = yaml.safe_load(Path(path).read_text())
    source = doc.get("source")
    if source != "emulated":
        raise ValueError(
            f"netem profile declares source={source!r}; only 'emulated' is "
            "accepted. See configs/netem_profiles.yaml header.")
    return [NetemRule(a=l["a"], b=l["b"], latency_ms=float(l["latency_ms"]),
                      bandwidth_mbps=float(l["bandwidth_mbps"]), source=source)
            for l in doc["links"]]
