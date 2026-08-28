#!/usr/bin/env python3
"""E11 / M7: hardware cross-check -- does the simulator predict what real
Kubernetes actually does?

WHAT WAS MISSING. RESULTS.md sec 9: "the ablations ran in simulation at
measured ratios, not on the tier hardware itself." e6_ablations reports
HORIZON at 2.54x over a structure-oblivious baseline, and that number comes
from sim/engine.py. If the simulator's makespan model is wrong, so is the
headline. This runs BOTH policies for real, on real Pods, and compares the
measured speedup against the simulator's prediction for the same sequence.

THE COMPARISON IS THE POINT. A real speedup on its own would only be another
number; what a cross-check has to establish is FIDELITY -- whether the
instrument that produced the paper's headline agrees with hardware. So the
figure of merit here is the discrepancy between predicted and measured
speedup, not the speedup itself.

BOTH POLICIES ARE IMPLEMENTED PROPERLY (golden rule 10). The baseline is
genuine LRU residency with real eviction, not a straw man that reloads on
every task. It keeps up to `capacity` models resident and evicts least-
recently-used, which is the strongest simple policy available without
knowledge of the future.

THE PREDICTOR IS ANCHORED, NOT ASSUMED. The anticipatory arm mispredicts at
M2's MEASURED miscoverage (delta = 0.088 from e8_eo_calibration) rather than
being clairvoyant. A perfect oracle would inflate the real arm exactly where
the paper is most vulnerable.

Cost: short-lived Pods on one already-running Spot node. Under $0.10.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import requests
from analysis.manifest import write_manifest

from mitosis.arb.broker import ArbDecision
from mitosis.arb.controller import PrewarmController, pod_name
from mitosis.arb.k8s_backend import NAMESPACE, K8sPrewarmBackend

OUT = Path(__file__).resolve().parent
CLASSES = ["smol360m", "qwen0.5b", "qwen1.5b"]
MEASURED_DELTA = 0.088          # e8_eo_calibration, target delta = 0.1
# Measured zeta on this substrate is ~12s median, ~21s p90 (e9_m3_controller),
# so 180s is roughly 9x the p90 -- generous for a slow warm, but short enough
# that a genuinely stuck Pod is not mistaken for a working one.
READY_TIMEOUT_S = 180.0
POLL_S = 1.0
NODE_CHECK_GRACE_S = 45.0       # how often to re-confirm the node still exists


class NodePreempted(RuntimeError):
    """The node the prewarm Pods are pinned to has gone away.

    A distinct exception rather than a generic failure because the response is
    different: results collected so far are still valid measurements and must
    be written out, whereas a bug in the policy code would invalidate them.
    """


# --- real substrate ---------------------------------------------------------


class LiveResidency:
    """Up to `capacity` model classes resident as real Pods, LRU-evicted.

    Keys are (slot, 0) rather than a semantic key so a class can be re-warmed
    later in the same run without colliding with its own earlier Pod name --
    Kubernetes will not create a Pod whose predecessor is still terminating.
    """

    def __init__(self, ctl: PrewarmController, backend: K8sPrewarmBackend,
                 node: str, capacity: int):
        self.ctl, self.backend, self.node, self.capacity = ctl, backend, node, capacity
        self.resident: dict[str, tuple[int, int]] = {}   # class -> key
        self.order: list[str] = []                        # LRU, oldest first
        self._slot = 0
        self.zetas: list[float] = []
        self.n_service_failures = 0

    def _next_key(self) -> tuple[int, int]:
        self._slot += 1
        return (self._slot, 0)

    def touch(self, model_class: str) -> None:
        if model_class in self.order:
            self.order.remove(model_class)
        self.order.append(model_class)

    def evict_lru(self, protect: set[str]) -> bool:
        """Evict the least-recently-used unprotected class. False if none is
        evictable -- every resident class is in use or about to be."""
        for cls in list(self.order):
            if cls in protect:
                continue
            key = self.resident.pop(cls, None)
            self.order.remove(cls)
            if key is not None:
                self.ctl.apply(ArbDecision("release", key=key))
            return True
        return False

    def start_warm(self, model_class: str, protect: set[str]) -> bool:
        """Begin warming a class. False if already resident, or if no room
        could be made.

        The second case is not a failure: at residency capacity with every
        resident class protected, a speculative warm simply cannot be placed,
        and the broker's gamma refusal path says the child is served the
        ordinary way. Looping until room appears would hang forever.
        """
        if model_class in self.resident:
            return False
        while len(self.resident) >= self.capacity:
            if not self.evict_lru(protect | {model_class}):
                return False
        key = self._next_key()
        self.ctl.apply(ArbDecision("prewarm", model_class=model_class,
                                   target_node=self.node, key=key))
        self.resident[model_class] = key
        self.touch(model_class)
        return True

    def wait_ready(self, model_class: str) -> float:
        """Block until the class is servable. Returns seconds actually waited.

        0.0 here is a MEASUREMENT, not missing data: an already-Ready Pod
        genuinely imposes no wait. That is the opposite case from
        PrewarmRecord.warmup_s, where None means never observed.

        Raises NodePreempted if the target node disappears. An earlier version
        did not check, and when this experiment's Spot node was preempted
        mid-run every task waited out the full timeout instead: five tasks x
        600s produced 3030s "makespans" that looked like catastrophic
        scheduling rather than a machine that no longer existed. Detecting it
        costs one API call per grace period and converts a silent 50-minute
        hang into an immediate, correctly-attributed abort.
        """
        key = self.resident[model_class]
        t0 = time.monotonic()
        next_liveness_check = t0 + NODE_CHECK_GRACE_S
        while time.monotonic() - t0 < READY_TIMEOUT_S:
            if self.ctl.records[key].ready_at is not None:
                break
            self.ctl.poll_ready()
            if self.ctl.records[key].ready_at is not None:
                break
            now = time.monotonic()
            if now >= next_liveness_check:
                if not self.backend.node_exists(self.node):
                    raise NodePreempted(
                        f"node {self.node} no longer exists; prewarm Pods pinned "
                        f"to it can never schedule")
                next_liveness_check = now + NODE_CHECK_GRACE_S
            time.sleep(POLL_S)
        waited = time.monotonic() - t0
        w = self.ctl.records[key].warmup_s
        if w is not None:
            self.zetas.append(w)
        return waited

    def serve(self, model_class: str) -> float | None:
        """One real completion against the resident server, one retry.

        Returns None if the completion could not be obtained. A None here
        invalidates the whole run for makespan purposes: the arm did not do
        the work it was supposed to time, so its elapsed seconds measure
        failed requests, not scheduling. run_* record this and main() excludes
        such sequences rather than reporting the elapsed time as a result --
        an early version of this experiment reported a 3.37x "speedup" that
        was entirely a reactive arm whose every completion had failed.

        The retry exists because the API-server proxy occasionally refuses a
        connection to a Pod that has only just passed its readiness probe,
        which is a property of the proxy rather than of the scheduler.
        """
        name = pod_name(self.resident[model_class])
        path = f"/api/v1/namespaces/{NAMESPACE}/pods/{name}:8080/proxy/completion"
        body = {"prompt": "Name one primary colour.", "n_predict": 16,
                "temperature": 0.0}
        for attempt in (0, 1):
            t0 = time.monotonic()
            try:
                r = self.backend._req("POST", path, body)
                if r.status_code == 200:
                    return time.monotonic() - t0
            except requests.RequestException:
                pass
            self.n_service_failures += 1
            if attempt == 0:
                time.sleep(2.0)
        return None

    def teardown(self) -> None:
        for cls, key in list(self.resident.items()):
            self.ctl.apply(ArbDecision("release", key=key))
        self.resident.clear()
        self.order.clear()


# --- the two policies, run for real -----------------------------------------


def run_reactive(seq, ctl, backend, node, capacity) -> dict:
    """Structure-oblivious LRU: provision on demand, evict least-recently-used."""
    res = LiveResidency(ctl, backend, node, capacity)
    t0 = time.monotonic()
    waits, services = [], []
    try:
        for cls in seq:
            res.start_warm(cls, protect={cls})
            waits.append(res.wait_ready(cls))
            res.touch(cls)
            services.append(res.serve(cls))
    finally:
        res.teardown()
    return {"policy": "reactive_lru", "makespan_s": time.monotonic() - t0,
            "waits_s": waits, "services_s": services, "zetas_s": res.zetas,
            "n_service_failures": res.n_service_failures,
            "valid": all(s is not None for s in services)}


def run_anticipatory(seq, ctl, backend, node, capacity, rng) -> dict:
    """HORIZON: open a reservation for the NEXT task when the current one
    starts, so the warm-up overlaps work that is already running."""
    res = LiveResidency(ctl, backend, node, capacity)
    t0 = time.monotonic()
    waits, services, hits, preds = [], [], 0, []
    try:
        for i, cls in enumerate(seq):
            res.start_warm(cls, protect={cls})
            waits.append(res.wait_ready(cls))
            res.touch(cls)

            # The reservation opens BEFORE the service call, so the next
            # model warms while this one is answering. This ordering is the
            # entire mechanism -- moving it after `serve` turns HORIZON into
            # a cache.
            if i + 1 < len(seq):
                truth = seq[i + 1]
                # Mispredict at M2's measured miscoverage.
                pred = (truth if rng.random() >= MEASURED_DELTA
                        else rng.choice([c for c in CLASSES if c != truth]))
                already = pred in res.resident
                placed = already or res.start_warm(pred, protect={cls, pred})
                preds.append({"predicted": pred, "truth": truth,
                              "already_resident": already, "placed": placed})
                # A hit requires the reservation to have actually been placed.
                # Counting a correct-but-unplaceable prediction as a hit would
                # credit anticipation for capacity it never got.
                if pred == truth and placed:
                    hits += 1

            services.append(res.serve(cls))
    finally:
        res.teardown()
    return {"policy": "horizon_anticipatory", "makespan_s": time.monotonic() - t0,
            "waits_s": waits, "services_s": services, "zetas_s": res.zetas,
            "n_correct_predictions": hits, "predictions": preds,
            "n_service_failures": res.n_service_failures,
            "valid": all(s is not None for s in services)}


# --- what the simulator says about the same sequence ------------------------


def simulate(seq, zeta: float, p_bar: float, capacity: int, delta: float,
             rng: random.Random) -> dict:
    """The simulator's makespan model, applied to the SAME sequence.

    Deliberately the minimal model the real arms implement -- LRU residency,
    reservations opened one task ahead -- so a discrepancy is attributable to
    the model rather than to the two arms measuring different things.
    """
    def reactive() -> float:
        resident, order, t = set(), [], 0.0
        for cls in seq:
            if cls not in resident:
                while len(resident) >= capacity:
                    old = order.pop(0)
                    resident.discard(old)
                t += zeta
                resident.add(cls)
            if cls in order:
                order.remove(cls)
            order.append(cls)
            t += p_bar
        return t

    def horizon() -> float:
        resident, order, t = set(), [], 0.0
        warming: dict[str, float] = {}         # class -> time it becomes ready
        for i, cls in enumerate(seq):
            if cls in resident:
                pass
            elif cls in warming:
                t = max(t, warming.pop(cls))   # partial overlap already paid
                resident.add(cls)
            else:
                t += zeta
                resident.add(cls)
            while len(resident) > capacity:
                old = order.pop(0)
                resident.discard(old)
            if cls in order:
                order.remove(cls)
            order.append(cls)

            if i + 1 < len(seq):
                truth = seq[i + 1]
                pred = (truth if rng.random() >= delta
                        else rng.choice([c for c in CLASSES if c != truth]))
                if pred not in resident and pred not in warming:
                    warming[pred] = t + zeta   # overlaps the service below
            t += p_bar
        return t

    r, h = reactive(), horizon()
    return {"sim_reactive_s": r, "sim_horizon_s": h, "sim_speedup": r / h}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", required=True)
    ap.add_argument("--sequences", type=int, default=10)
    ap.add_argument("--length", type=int, default=5)
    ap.add_argument("--capacity", type=int, default=2)
    ap.add_argument("--switch-prob", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    seqs = []
    for s in range(args.sequences):
        cur = rng.choice(CLASSES)
        seq = [cur]
        for _ in range(args.length - 1):
            if rng.random() < args.switch_prob:
                cur = rng.choice([c for c in CLASSES if c != cur])
            seq.append(cur)
        seqs.append(seq)

    backend = K8sPrewarmBackend()
    print(f"node={args.node}  {args.sequences} sequences x {args.length} tasks "
          f"x 2 policies = {args.sequences * 2} runs\n")

    rows = []
    print(f"{'seq':>4} {'sequence':<34} {'reactive_s':>11} {'horizon_s':>10} {'speedup':>8}")
    preempted = False
    for i, seq in enumerate(seqs):
        try:
            ctl_r = PrewarmController(backend=backend)
            r = run_reactive(seq, ctl_r, backend, args.node, args.capacity)
            ctl_h = PrewarmController(backend=backend)
            h = run_anticipatory(seq, ctl_h, backend, args.node, args.capacity,
                                 random.Random(args.seed * 1000 + i))
        except NodePreempted as e:
            # Stop cleanly and keep what was already measured. Sequences that
            # completed before the preemption are unaffected by it.
            print(f"\nNODE PREEMPTED during sequence {i}: {e}")
            print(f"Stopping. {len(rows)} sequence(s) completed before the "
                  f"preemption remain valid measurements.")
            preempted = True
            break
        except KeyboardInterrupt:
            print(f"\nInterrupted during sequence {i}; keeping {len(rows)} "
                  f"completed sequence(s).")
            preempted = True
            break
        sp = r["makespan_s"] / h["makespan_s"]
        valid = r["valid"] and h["valid"]
        rows.append({"seq_index": i, "sequence": seq, "reactive": r, "horizon": h,
                     "measured_speedup": sp, "valid": valid,
                     "n_service_failures": r["n_service_failures"] + h["n_service_failures"],
                     "controller_errors": ctl_r.stats()["n_backend_errors"]
                                          + ctl_h.stats()["n_backend_errors"]})
        flag = "" if valid else "  EXCLUDED (a completion failed)"
        print(f"{i:4d} {','.join(c[4:] for c in seq):<34} "
              f"{r['makespan_s']:11.1f} {h['makespan_s']:10.1f} {sp:7.2f}x{flag}")

        # Checkpoint after EVERY sequence. This experiment runs on preemptible
        # capacity and has now lost two full runs to preemption -- one of them
        # 7 sequences deep, all of it discarded because results were only
        # written at the end. Each sequence is ~2 minutes of real cluster time;
        # throwing away twenty minutes of valid measurement because minute
        # twenty-one failed is the same mistake M0 already paid for and fixed
        # with checkpointing (docs/M0_STATUS.md).
        (OUT / "partial_rows.json").write_text(json.dumps(
            {"complete": False, "n_rows": len(rows), "node": args.node,
             "seed": args.seed, "rows": rows}, indent=1))

    # EXCLUSION, applied before any statistic. A run whose completion failed
    # did not perform the work its elapsed time is supposed to measure, so its
    # makespan times failed HTTP requests instead of scheduling. Including such
    # a run once produced a "3.37x speedup" that was purely a reactive arm in
    # which every completion had failed -- exactly the fabricated measurement
    # golden rule 6 forbids.
    valid_rows = [r for r in rows if r["valid"]]
    excluded = [r for r in rows if not r["valid"]]
    if excluded:
        print(f"\nEXCLUDED {len(excluded)} of {len(rows)} sequences (a completion "
              f"failed): {', '.join(str(r['seq_index']) for r in excluded)}")
    if not valid_rows:
        print("No valid sequences. Reporting the failure, not a number.")
        (OUT / "raw_results.json").write_text(json.dumps(
            {"error": "no valid sequences", "rows": rows}, indent=2))
        sys.exit(1)

    all_z = [z for row in rows for arm in ("reactive", "horizon") for z in row[arm]["zetas_s"]]
    all_p = [p for row in rows for arm in ("reactive", "horizon")
             for p in row[arm]["services_s"] if p is not None]
    if not all_z or not all_p:
        print("\nNo zeta or service measurements -- cannot cross-check. Reporting the gap.")
        (OUT / "raw_results.json").write_text(json.dumps(
            {"error": "insufficient measurements", "rows": rows}, indent=2))
        sys.exit(1)

    zeta, p_bar = statistics.median(all_z), statistics.median(all_p)
    print(f"\nmeasured on hardware: zeta={zeta:.2f}s  p_bar={p_bar:.2f}s  "
          f"zeta/p_bar={zeta / p_bar:.2f}  (n_zeta={len(all_z)}, n_p={len(all_p)})")

    zs = sorted(all_z)
    print(f"zeta distribution: median {statistics.median(zs):.1f}s  "
          f"p90 {zs[int(0.9 * (len(zs) - 1))]:.1f}s  max {zs[-1]:.1f}s (n={len(zs)})")
    print("  The right tail is real, not noise to be discarded: a speculative "
          "warm contends")
    print("  with the co-resident server for CPU and GCS bandwidth, so one "
          "sequence's ratio")
    print("  can be dominated by a single slow warm rather than by the policy.")

    print(f"\n--- simulator fidelity at the MEASURED zeta/p_bar ---")
    print(f"{'seq':>4} {'measured':>9} {'predicted':>10} {'abs err':>8} {'rel err':>8}")
    for row in valid_rows:
        sim = simulate(row["sequence"], zeta, p_bar, args.capacity,
                       MEASURED_DELTA, random.Random(args.seed * 1000 + row["seq_index"]))
        row["sim"] = sim
        row["speedup_abs_error"] = sim["sim_speedup"] - row["measured_speedup"]
        row["speedup_rel_error"] = row["speedup_abs_error"] / row["measured_speedup"]
        print(f"{row['seq_index']:4d} {row['measured_speedup']:8.2f}x "
              f"{sim['sim_speedup']:9.2f}x {row['speedup_abs_error']:+8.2f} "
              f"{row['speedup_rel_error'] * 100:+7.1f}%")

    meas = [r["measured_speedup"] for r in valid_rows]
    pred = [r["sim"]["sim_speedup"] for r in valid_rows]
    rel = [abs(r["speedup_rel_error"]) for r in valid_rows]
    # POOLED estimator alongside the per-sequence median. With one repeat per
    # sequence a single slow warm moves that sequence's ratio by multiples, so
    # a median of ratios is fragile here; the pooled ratio of total times
    # answers the question that survives that noise -- over all this work, how
    # much wall-clock did anticipation actually save?
    pooled = (sum(r["reactive"]["makespan_s"] for r in valid_rows)
              / sum(r["horizon"]["makespan_s"] for r in valid_rows))
    verdict = {
        "n_sequences_attempted": len(rows),
        "n_sequences_valid": len(valid_rows),
        "n_sequences_excluded": len(excluded),
        "excluded_seq_indices": [r["seq_index"] for r in excluded],
        "pooled_speedup": pooled,
        "zeta_median_s": statistics.median(zs),
        "zeta_p90_s": zs[int(0.9 * (len(zs) - 1))],
        "zeta_max_s": zs[-1],
        "n_runs": len(valid_rows) * 2,
        "measured_zeta_s": zeta, "measured_p_bar_s": p_bar,
        "measured_zeta_over_p_bar": zeta / p_bar,
        "median_measured_speedup": statistics.median(meas),
        "median_predicted_speedup": statistics.median(pred),
        "median_abs_rel_error": statistics.median(rel),
        "max_abs_rel_error": max(rel),
        # The direction matters for the paper: a simulator that OVER-predicts
        # means the headline is optimistic, and that must be said plainly.
        "simulator_over_predicts": statistics.median(pred) > statistics.median(meas),
    }
    print(f"\npooled speedup (all valid) {pooled:.2f}x")
    print(f"median measured speedup   {verdict['median_measured_speedup']:.2f}x")
    print(f"median predicted speedup  {verdict['median_predicted_speedup']:.2f}x")
    print(f"median |relative error|   {verdict['median_abs_rel_error'] * 100:.1f}%"
          f"   (worst {verdict['max_abs_rel_error'] * 100:.1f}%)")
    print("simulator " + ("OVER-predicts the advantage: the headline is optimistic "
                          "and must be reported as such."
                          if verdict["simulator_over_predicts"] else
                          "UNDER-predicts the advantage: hardware does at least as "
                          "well as simulated."))

    (OUT / "raw_results.json").write_text(json.dumps({
        "node": args.node, "classes": CLASSES, "capacity": args.capacity,
        "sequences": args.sequences, "length": args.length,
        "switch_prob": args.switch_prob, "seed": args.seed,
        "measured_delta": MEASURED_DELTA,
        "verdict": verdict, "rows": rows,
        "node_preempted_mid_run": preempted,
        "exclusion_rule": ("a sequence is excluded from every statistic if any "
                           "completion in either arm failed; its elapsed time "
                           "measures failed requests, not scheduling"),
        "note": ("zeta here is PROVISIONING-path (Pod create -> Ready), the same "
                 "quantity as e9_m3_controller and NOT M0's in-process model-load "
                 "zeta. p_bar is inflated by the API-server proxy hop, which "
                 "deflates zeta/p_bar and makes the comparison conservative."),
    }, indent=2))
    print(f"\nWrote {OUT / 'raw_results.json'}")
    # The checkpoint has served its purpose once the real output exists;
    # leaving it behind would put a second, staler copy of the rows on disk.
    (OUT / "partial_rows.json").unlink(missing_ok=True)
    write_manifest(OUT, experiment="e11_hw_crosscheck",
                   params={"node": args.node, "sequences": args.sequences,
                           "length": args.length, "capacity": args.capacity,
                           "switch_prob": args.switch_prob, "seed": args.seed,
                           "measured_delta": MEASURED_DELTA, "classes": CLASSES})


if __name__ == "__main__":
    main()
