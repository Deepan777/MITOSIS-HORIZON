# Methodology disclosures

Everything in this file is a limitation that must appear in the paper. It
exists so no reviewer discovers any of it for the first time in the results.

## 1. Inter-tier latency is EMULATED, not measured

CLAUDE.md golden rule 1 pins this project to **one zonal GKE cluster in
`us-central1-a`**, where real node-to-node latency is ~0.1ms. A genuine
edge-regional-cloud continuum differs by three orders of magnitude, so the
tier separation the architecture is about does not physically exist in this
project's own infrastructure and could not be created without violating the
single-zone rule (which exists because a regional cluster is not covered by
the $74.40/month GKE credit -- see cost_model.md sec 1).

The resolution, committed to in THREATS_TO_VALIDITY #6 and implemented in
`configs/netem_profiles.yaml`: emulate the WAN with `tc netem` and disclose
it. Every inter-tier latency in every M5 result comes from that file, which
declares `source: emulated`, and `vde/placement.py` REFUSES to load a profile
claiming to be measured.

Only one number in that file matches reality: the 0.1ms intra-tier figure --
and `experiments/e10_netem_live` has now measured it as **0.057ms median TCP
connect** on this cluster, so the file's 0.1ms is a conservative statement of
the intra-zone case rather than an unverified one.

**The emulator is now calibrated rather than merely specified.**
`experiments/e10_netem_live` applies each declared link with `tc netem` on a
real node and measures the resulting TCP connect time: all three links land
within **0.21 ms (0.74%) of their configured delay**, and the qdisc is confirmed
present by `tc qdisc show` in each case. That converts "these latencies could
be produced" from an assumption about the emulator into a property of it with
a stated error.

It does NOT upgrade the profile to `source: measured`, and the loader still
refuses any profile that claims to be. netem reproduces a latency; it does not
move machines into different regions. What was verified is the instrument, not
the continuum.

**What this licenses:** claims about replica-placement POLICY -- which tiers a
policy selects, and how that choice trades worst-case latency against replica
count. The policy logic is real and tested.

**What it does not license:** any claim that MITOSIS was validated on a real
multi-region deployment, or any absolute latency number presented as measured.

## 2. The edge tier is emulated hardware

`e2-medium` Spot VMs stand in for edge devices. They are ordinary cloud VMs in
the same datacentre as the "cloud" tier. M0 additionally established that this
tier cannot host two model classes at once without being evicted for memory
pressure (THREATS #12), which is a property of the stand-in, not of edge
hardware generally.

## 3. Small models stand in for production-scale ones

0.5B / 1.5B / 7B quantised models stand in for the 70B+ models a real
deployment would serve. M0's central finding makes this disclosure sharper
rather than weaker: zeta/p_bar is a property of the (model size, hardware)
PAIR, and the measured ratios ranged 0.25 to 9.69 across exactly these
substitutions. The paper must state which pairing produced which number
rather than quoting a single representative ratio.

## 4. M3's ARB is a controller, not a scheduler plugin

The ambitious form of M3 replaces kube-scheduler's binding decision. The
implemented form decides what to pre-warm, where, and when, and leaves
placement to kube-scheduler. The mechanism under test -- hiding zeta behind a
parent's remaining service time -- is identical; displacing kube-scheduler is
not attempted. Say which one was built.

Both halves now exist. `arb/broker.py` makes the decision; `arb/controller.py`
carries it out as real Pods through `arb/k8s_backend.py`, and
`experiments/e9_m3_controller` exercises it against the live cluster. An
earlier version of this file, and RESULTS.md sec 9, correctly recorded that
the second half was missing; that gap is closed.

The controller pins each prewarm Pod to a named node via `nodeName`, which
BYPASSES kube-scheduler rather than extending it. That is a deliberate scope
choice and the reason this remains a controller: it demonstrates speculative
residency under a gamma cap without claiming scheduler integration.

## 5. M2's oracle is conformal, not a GNN

The original design called for a trained GNN. M0's corpus is 3,130 nodes over
213 workflows, which cannot support one without overfitting, and a GNN's
reported epsilon/delta would then be an artefact rather than a measurement.
`eo/conformal.py` uses split conformal prediction over a conditioned empirical
distribution, whose coverage guarantee holds at this sample size. Reported
epsilon and delta are measured on a held-out, workflow-level split.

## 6. Statistical conventions

- p_bar uses the MEAN, not the median, wherever it enters zeta/p_bar. The
  distribution is right-skewed, so the mean is the conservative choice: it
  makes the ratio smaller and the claim weaker.
- p_bar excludes tool nodes, which consume no model tokens. Including them
  would deflate p_bar and inflate zeta/p_bar in the project's own favour.
- zeta is reported as a RANGE across runs, never a point estimate. The same
  7B on the same T4 measured 83.55s and 45.27s in two sessions.
