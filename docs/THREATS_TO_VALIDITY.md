# Threats to validity (living document -- update as the project progresses)

Write entries here AS issues are found, not retroactively at submission time.

## Known now (from the sandbox-scaffolding phase)

1. ~~**M0 has not run on real data.**~~ **RUN 2026-08-25 on a real GKE
   `e2-medium` Spot node.** Split verdict: H1 (structural entropy) PASSES at
   0.471; H2 (zeta/p_bar > 5) FAILS at 0.96. See docs/M0_STATUS.md. Two new
   threats follow from it:
   1a. **The measured H(v) depends on a harness design decision.** The first
       revision let only planner nodes branch, which capped measured H(v) at
       "fraction of nodes that are planners" (0.171, a FAIL). Allowing worker
       nodes to spawn follow-ups ReAct-style raised it to 0.471, a PASS. The
       change was made once, for a stated realism reason, AFTER seeing the
       first result -- so it is post-hoc and must be reported as such, with
       both numbers. It is not a free parameter to tune further.
   1b. **4 of 10 tasks were lost to token-budget truncation** in that run.
       Recorded in the manifest rather than hidden, but it biases the corpus
       toward tasks that fit the budget and must be fixed before the
       definitive run.
2. **`e1_zeta_sweep` / `e2_epsilon_sweep` validate the QUALITATIVE shape of
   Theorems 1-2** (monotonicity, boundedness) using a heuristic LRU +
   round-robin baseline and a synthetic conformal predictor with exactly
   controllable epsilon/delta -- NOT the literal tight constant from the
   adversarial proof construction, and not (yet) on real hardware with real
   zeta. See each experiment's figure caption for the precise claim being
   tested.
3. **HorizonScheduler as implemented anticipates only one level ahead**
   (reserves against the immediate parent's start). At zeta/p_bar >> 1 this
   structurally caps how much of zeta can be hidden — see the note in
   `experiments/e2_epsilon_sweep/run.py`. The epsilon-sweep experiment
   deliberately runs at zeta/p_bar=1 for exactly this reason. Multi-level
   (recursive) anticipation is future work for the real M3 ARB.
4. **`scl/semantic_key.py` is exact-match, not LSH-over-embeddings.** Safe
   (never over-collides) but doesn't yet test the sigma-radius / key-radius
   coupling that Theorem 3's induction depends on. See CLAUDE.md's
   "known, deliberate simplifications".
5. **CPU energy will be *estimated* (TDP-scaled utilisation model), not
   measured** -- RAPL/MSR is not accessible inside GCE VMs. GPU energy, if
   the optional GPU tier is ever enabled, is measured via NVML. Every energy
   number must carry its `measured`/`estimated` tag (stf/schema.py
   `energy_source`) -- this is enforced by the schema itself (the field is
   required, not nullable-and-ignored).
6. **The edge tier is emulated** (small Spot VMs + tc netem WAN-latency
   shaping), not real edge hardware. State this plainly in the paper.
   **PARTIALLY RESOLVED 2026-08-27.** The netem half is no longer an
   assumption: `experiments/e10_netem_live` applies every link in
   `configs/netem_profiles.yaml` with `tc netem` on a real node and measures
   the result. All three links land within **0.21 ms (0.74%)** of their
   configured delay, each qdisc confirmed by `tc qdisc show`, with the
   baseline returning to 0.055ms after teardown. Measured intra-cluster TCP
   connect is **0.057ms**, which independently supports the profile's 0.1ms
   intra-tier figure.
   What remains unresolved is the part netem cannot fix: the machines are
   still all in `us-central1-a`, and small Spot VMs are still not edge
   hardware. The emulator is now calibrated; the substrate is still a
   stand-in.
7. ~~**Terraform has been syntax-checked (python-hcl2) but not
   `terraform validate`/`plan`-checked** against the real provider schema.~~
   **RESOLVED 2026-08-19.** `terraform validate` and `terraform plan` both run
   clean against `hashicorp/google ~> 5.0` with real credentials (from Cloud
   Shell, project `${GCP_PROJECT}`): "Success! The configuration is valid",
   `Plan: 18 to add, 0 to change, 0 to destroy`. The plan surfaced one real
   defect -- unpinned node boot disks defaulting to 100GB pd-balanced -- now
   fixed in the IaC and written up in `docs/cost_model.md` sec 2.1.
   Note the root module never instantiates `modules/janitor`, so its
   `kubernetes_cron_job_v1` resource is currently dead code and its provider
   is undeclared; wiring the janitor in will require adding the `kubernetes`
   provider to `required_providers` first.
8. **Small models (0.5B-3B) stand in for the 70B+ models a real deployment
   would use.** The methodology argument (zeta/p_bar is scale-invariant, and
   this regime actually covers MORE of the interesting range than
   70B-on-H100 would) is written up in the original proposal's implementation
   plan -- restate it in the paper's methodology section, don't just assert it.

9. **p_bar is measured with TWO model servers co-resident on one node, which
   inflates it and therefore DEFLATES zeta/p_bar.** Every M0 run starts one
   `llama-server` per model class on the same node so that both classes' zeta
   can be measured on identical hardware and model-class switching can occur.
   The cost is CPU/GPU contention between them. The evidence is unambiguous and
   backwards-looking: on the edge tier the 0.5B model measured p_bar = 79.6s
   and 87.5s while the LARGER 1.5B measured 28.0s and 43.8s in the same runs.
   A smaller model cannot genuinely be slower; the 0.5B is the entry class and
   handles ~4x more nodes, so it absorbs more of the contention.

   Direction of the bias is conservative -- true single-server p_bar is lower,
   so true zeta/p_bar is HIGHER than reported, meaning the H2 failures reported
   so far are if anything understated in the project's own favour. It must
   still be stated, and a dedicated-server p_bar measurement is the clean fix
   if H2 ends up near the threshold rather than far from it.

10. **zeta is a distribution, not a constant.** The same model on the same
    machine type measured 43.89s, 22.76s and 39.38s (1.5B on `e2-medium`)
    across three runs, and 1.51s/1.78s/1.01s (0.5B). Reporting a single zeta
    per (machine, model) would be a fiction; the corpus carries every
    measurement and the paper should quote spread, not a point estimate.

11. **zeta has a cold/warm structure with a ~22x gap.** On the T4, the 7B
    measured 83.55s cold-ish versus 3.76s when reloaded warm moments later.
    Which figure applies depends entirely on whether a scheduler cold-starts a
    model on a scaled-from-zero node or reuses a resident one -- so any
    zeta/p_bar claim must say WHICH zeta it used. `serving/run_m0.py` labels
    its measurement "page-cache-warm lower bound on cold load" for this reason.

12. **The edge tier cannot host two model classes at once -- pods are EVICTED
    for memory pressure, not preempted.** `m0-edge-030718-brwxx` ran 1h43m and
    then died with `reason: Evicted`, `exitCode: 137`, "node was low on
    resource: memory", on a node that stayed Ready. Earlier edge failures were
    attributed to Spot preemption in this session's notes; at least this one
    was not, and the repeatable ~19-23-task lifetime suggests others were the
    same.

    Cause: `e2-medium` offers ~2.9Gi allocatable and the job starts one
    llama-server per model class (0.5B ~0.4GB + 1.5B ~1.1GB of weights), whose
    KV caches then grow as contexts fill. Memory creeps until the kubelet
    evicts the pod.

    Consequences for the corpus: edge runs terminate around 19-23 of 60 tasks,
    so the edge sample is a TRUNCATED PREFIX of the task list rather than a
    random sample of it. Since `load_tasks` sorts by task_id before sampling,
    the edge tier systematically over-represents low-numbered GSM8K tasks and
    under-represents the HotpotQA family entirely. H1 pooled across tiers is
    therefore weighted toward math tasks on the edge side. The GPU runs, which
    completed all 40 tasks, do not have this problem.

    Fix for any future edge run: serve ONE model class per edge node (losing
    model-switch edges on that tier), or move the two-class configuration to
    `regional` (`e2-standard-4`, 16GB). Not retrofitted to the runs already
    collected.

13. **The M3 controller pins prewarm Pods with `nodeName`, which does not
    survive preemption.** `arb/controller.py` places each speculative Pod on a
    named node, bypassing kube-scheduler. That is a deliberate scope choice
    (METHODOLOGY sec 4: a controller, not a scheduler plugin), but it has a
    consequence worth stating rather than discovering: when the node is
    preempted, its Pods do not reschedule elsewhere -- they become permanently
    unschedulable.

    Observed, not hypothesised. During the first full `e11_hw_crosscheck` run
    the regional Spot node was preempted mid-experiment. Because nothing
    checked node liveness, every subsequent task waited out its full 600s
    readiness timeout, producing "makespans" of ~3030s (5 tasks x 600s) that
    looked like catastrophic scheduling rather than a machine that no longer
    existed. Three sequences were affected.

    Fixed for the measurement, not for the design: `K8sPrewarmBackend
    .node_exists()` plus a liveness check in the experiment's wait loop now
    raise `NodePreempted`, abort cleanly, and keep the sequences that
    completed beforehand. The underlying brittleness is inherent to
    `nodeName` pinning and would be resolved only by the scheduler-plugin form
    of M3, which was not built.

    For the paper: report that anticipatory reservations on preemptible
    capacity need a liveness path, and that this project's controller
    demonstrates the mechanism rather than a production-grade placement layer.

14. **A failed completion can masquerade as a slow one.** `e11_hw_crosscheck`
    measures makespan by wall-clock around real inference calls. When those
    calls fail, the elapsed time measures failed HTTP requests, not
    scheduling. In the first full run this produced a reactive arm whose every
    completion had failed and whose elapsed time yielded an apparent **3.37x
    speedup for HORIZON** -- a number that would have been entirely an
    artefact of the baseline breaking.

    Now excluded by rule: a sequence contributes to no statistic unless every
    completion in BOTH arms succeeded, and the count of excluded sequences is
    reported alongside every result. This is golden rule 6 applied to timing
    rather than to values -- a run that did not do the work has no makespan,
    rather than a large one.

15. **A named architecture component, CDP, was removed rather than invented.**
    The original scaffold listed six components in CLAUDE.md's vocabulary --
    EO, ARB, SCL, VDE, CDP, RAC -- and created a package directory for each.
    Five of them have implemented modules whose docstrings cite the Definition
    or Milestone they realise. CDP had none: an exhaustive search of the
    repository found the acronym in exactly three places, namely the
    vocabulary list itself, a "not done" note in RESULTS.md, and an
    auto-generated file listing its empty `__init__.py`. No expansion of the
    acronym, no definition, and no design note existed anywhere.

    Resolved 2026-08-27 by REMOVING it from the architecture description and
    deleting the empty package. The alternative -- inventing a plausible
    meaning to fill the gap -- would have put a fabricated component into a
    paper's architecture section, which is a more serious defect than
    describing five components instead of six.

    Disclosure for the paper: MITOSIS as evaluated comprises five components.
    If earlier drafts or the original prompt pack name a sixth, that is why it
    is absent. Reinstating it requires a specification first, not a name.

16. **The M7 simulator-fidelity bias has no stable direction.** The hardware
    cross-check was run twice on two different Spot nodes. Run A (10 valid
    sequences) had the simulator OVER-predicting the speedup, 1.09x predicted
    against 1.06x measured. Run B (12 valid sequences, 0 excluded) had it
    UNDER-predicting, 1.07x against 1.09x. The offset is ~2-3 percentage
    points in both cases and its SIGN REVERSED between them.

    An intermediate draft of RESULTS.md sec 11 asserted, on run A alone, that
    the makespan model was "mildly optimistic" and that simulated speedups
    should therefore be read as an upper end. Run B contradicts that, and the
    claim has been withdrawn. What survives is magnitude only: the model
    agrees with hardware to within 6-8% median relative error, with the
    residual bias indistinguishable from run-to-run variance.

    The lesson generalises beyond this experiment: a ~3-point directional
    effect measured once on preemptible cloud hardware, where the provisioning
    tail runs to 9x the median (sec 11.2), is not a finding. Any directional
    claim about the simulator needs more than one run to support it.
