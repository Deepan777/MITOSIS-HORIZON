# Project status (update this file as work progresses -- it is the source of truth)

> **Superseded.** This is a development record from before the simulator was corrected.
> Its makespan ratios are withdrawn; see "Correction to earlier releases" in `README.md`.

Last updated: 2026-08-19 -- first session with real GCP access.

## Done, real, tested ($0 GCP cost)
- Formal model: `src/mitosis/model/` -- types, PWG, entropy/tail estimation,
  continuum substrate, sigma-equivalence + Lipschitz drift accounting, SXO
  ledger/checker. 30 tests.
- Simulator: `src/mitosis/sim/` -- SyntheticKernel (parametric expansion
  process), workload pre-sampling, three schedulers (StructureObliviousLRU,
  PrewarmAllOracle, HorizonScheduler), synthetic conformal predictor with
  exactly-controllable epsilon/delta, SimPy discrete-event engine.
- **E1 (Theorem 1 validation)**: complete, `experiments/e1_zeta_sweep/` --
  210 runs, 15 seeds x 5 zeta/p_bar ratios x 3 k values, bootstrap CIs,
  monotonicity checks all pass, figure rendered.
- **E2 (Theorem 2 validation)**: complete, `experiments/e2_epsilon_sweep/` --
  252 runs, both consistency (ratio->1.09 at epsilon=0) and robustness
  (1.00x the oblivious ceiling at epsilon=1) arms confirmed, figure rendered.
- **E3 (SXO crash-injection, Theorem 3 / M4 gate)**: complete,
  `experiments/e3_sxo_crash/` -- 1,920 runs crashing at every phase boundary
  against a REAL SQLite-backed persistent commit log (connections genuinely
  closed and reopened between crash and retry), 0 duplicated irrevocable
  effects, sigma-violation check verified non-vacuous (0% at noise below
  sigma, 60% at noise well above sigma).
- STF schema + local (SQLite) store + synthetic pipeline-test corpus +
  plasticity-statistics script, all tested, with a hard safety default that
  refuses to produce a gate verdict on synthetic data.
- `analysis/`: bootstrap CI, Holm-Bonferroni, Cliff's delta -- tested.
- `analysis/plotting.py`: dataviz-skill-validated palette (blue/orange/aqua,
  all-pairs CVD + normal-vision floors pass), consistent style across figures.
- Terraform: full IaC for the service map in docs/service_map.md,
  HCL-syntax-validated.
- `scripts/cost_guard.py`, `scripts/janitor.py`, `scripts/measure_zeta.py`:
  written and tested (mocked/dry-run where real GCP access is required).
- `docs/cost_model.md`: full-lifecycle cost audit, ~$5-12 designed spend
  against the $57 cap, with the M7 ablation-lattice design flaw from the
  original prompt pack identified and fixed (leave-one-out, not full
  cross-product).

## Done in the 2026-08-19 session (first real GCP access, $0 spent so far)
- Environment: 40/40 tests confirmed passing on Python 3.11.5 (Windows).
  NOTE: `make`/`uv`/`terraform` do not exist on the operator's laptop and the
  Makefile's recipes are POSIX-only; setup was reproduced by hand. The laptop
  is deliberately used for Claude Code and `gcloud` ONLY -- no project
  dependencies, no model weights, no local execution of experiments.
- GCP project `${GCP_PROJECT}` created, billing account linked, and the
  service-map APIs enabled (+ `monitoring.googleapis.com`, which the budget
  module's notification channel requires and main.tf's API list omits).
- Google Cloud Shell adopted as the terraform/kubectl host: free, creates no
  billable resource, and keeps the laptop clean. Terraform 1.9.8 installed
  into Cloud Shell's persistent `$HOME/bin`.
- **`terraform validate` + `terraform plan` now pass against the real
  `hashicorp/google ~> 5.0` provider** (resolves THREATS_TO_VALIDITY #7).
  Plan is `18 to add, 0 to change, 0 to destroy`, every resource inside
  docs/service_map.md. NOT applied yet -- awaiting human go-ahead.
- **Infrastructure is UP.** `terraform apply` created all 19 resources in
  `${GCP_PROJECT}`: zonal GKE cluster `mitosis` (us-central1-a, RUNNING),
  four Spot node pools (system e2-small min=max=1; edge e2-medium 0-2;
  regional e2-standard-4 0-1; cloud e2-standard-8 0-1), GCS bucket, BigQuery
  datasets `mitosis` + `billing_export`, Artifact Registry repo, budget +
  email notification channel. Terraform state now lives in
  `gs://${GCS_BUCKET}/terraform/` (versioned) rather than on
  whichever machine last ran apply.
- **Currency defect found and fixed before any experiment:** the billing
  account is INR-denominated. The budget module hardcoded USD (Terraform
  failed with an opaque 400), and more dangerously `cost_guard.py` compared an
  INR `cost` column against a cap of `57`, which would have aborted every run
  at ~Rs.46 of spend while looking healthy. Everything is now INR-native with
  no exchange rate anywhere, and the guard verifies the export's `currency`
  column and aborts on mismatch. See docs/cost_model.md sec 0.
- **Cost defect found and fixed before any spend:** all four node pools left
  `disk_size_gb`/`disk_type` unset, so GKE's 100GB pd-balanced default would
  have applied (~$10/month for the always-on system node alone, on a $57 cap,
  with persistent disk NOT covered by Spot discounts). Disks are now pinned to
  pd-standard at 20/30/30/50GB. Written up in docs/cost_model.md sec 2.1,
  which also corrects sec 2's claim that idle cluster cost can be driven to $0
  by `make down` -- it cannot, because the system pool is min_node_count=1.

## M2-M7 STATUS after the 2026-08-26 build session

Plan and approved decisions: `docs/M2_M7_PLAN.md`. Disclosures that must
appear in the paper: `docs/METHODOLOGY.md`. 131 tests passing.

| Milestone | State | Evidence |
|---|---|---|
| **M0** plasticity gate | **DONE -- PASS** | H1=0.623, H2=9.69 over 3,130 nodes / 9 runs |
| **M1** Theorems 1-2 | DONE (pre-existing) | e1_zeta_sweep, e2_epsilon_sweep |
| **M2** Expansion Oracle | **DONE** | `eo/conformal.py`; epsilon/delta MEASURED, e8_eo_calibration |
| **M3** ARB | **PARTIAL** | broker logic done + 15 tests; cluster controller NOT built |
| **M4** SCL on Postgres | **DONE** | 1,920 crash injections, 0 duplicates, verified in SQL |
| **M5** VDE placement | **PARTIAL** | policy done + 13 tests; latencies EMULATED, no live netem |
| **M6** baselines | **DONE** | 5 baselines incl. Belady MIN, 24 tests |
| **M7** evaluation | **PARTIAL** | e6_ablations at measured ratios; full 230-run matrix not run |

### The headline result (M6/M7, `experiments/e6_ablations/`)

At the zeta/p_bar values MEASURED in M0, HORIZON's advantage over a
structure-oblivious scheduler tracks Theorem 1's prediction, and at the
highest measured ratio it **exceeds the clairvoyant optimal cache**:

| measured zeta/p_bar | HORIZON | Belady MIN (optimal cache) | OPT proxy |
|---|---|---|---|
| 9.69 (7B / T4) | 2.54x (withdrawn) | 1.14x | 8.51x |
| 1.13 (1.5B / T4) | 1.65x (withdrawn) | 1.08x | 1.97x |
| 0.25 (1.5B / e2-standard-4) | 1.06x (withdrawn) | 1.03x | 1.17x |

Belady's MIN is provably the best any EVICTION policy can do, so beating it
cannot be explained by better caching. The remaining mechanism is the one the
paper claims: reservations open when a parent STARTS, so the load overlaps
work already running. At zeta/p_bar = 0.25 every policy collapses to ~1.0,
which is what Theorem 1 says must happen and is reported rather than omitted.

### M2's measured calibration (`experiments/e8_eo_calibration/`)

| target delta | empirical delta | measured epsilon |
|---|---|---|
| 0.05 | 0.043 | 0.221 |
| 0.10 | 0.088 | 0.188 |
| 0.20 | 0.181 | 0.095 |
| 0.30 | 0.255 | 0.015 |

Empirical miscoverage is at or under target at every operating point. These
are the first MEASURED values of epsilon and delta in the project -- until
now both were parameters `sim/predictor.py` set by construction. The real
oracle sits at the favourable end of e2_epsilon_sweep's envelope, so
Theorem 2's well-calibrated-predictor assumption is supported rather than
assumed.

### What is honestly NOT done

- **M3 controller**: the broker decides; nothing turns decisions into Pods.
- **M5 live netem**: `tc netem` rules are specified in
  `configs/netem_profiles.yaml` but never applied to real nodes. All M5
  latency is emulated and labelled as such in every result it produces.
- **M7 full matrix**: e6_ablations covers the ablation comparison at three
  measured regimes. The gamma sweep (40 runs), delta sweep (30) and hardware
  cross-check (20) from cost_model.md sec 4 are not run.
- **M8 scale-out**, and **the paper itself** (`paper/` is empty).

## M0 GATE: **PASS** -- 2026-08-26 (final)

**H1 = 0.602 (>= 0.40) and H2 = 9.69 (> 5). Both conjuncts satisfied on
1,305 real STF nodes / 104 workflows across 6 runs.** Full write-up in
docs/M0_STATUS.md; verdict and figure regenerate from raw traces via
`experiments/e0_plasticity/analyze_m0_runs.py`.

The passing H2 came from a 7B model on an NVIDIA T4 (zeta 45.27s,
p_bar 4.67s over 309 nodes). The headline finding is sharper than the gate
asked for: **zeta/p_bar is a property of the (model size, hardware) PAIR.**
Measured ratios ranged 0.52 to 9.69, and only the large-model-on-fast-hardware
configuration cleared 5. Small-model-on-GPU (1.13) and mid-model-on-CPU
(0.52-2.43) both fail -- which is why the earlier CPU-tier FAIL was a regime
property, not a refutation.

M0 is therefore CLEARED and the downstream milestones are unblocked. The
caveats in docs/M0_STATUS.md (zeta run-to-run variance, co-residency inflation
of p_bar, the post-hoc harness change behind H1) must travel with any paper
claim built on this.

## Superseded: first real gate run -- 2026-08-25 (split verdict)

**The M0 gate ran on real agent traces on a real GKE tier node.** Full write-up
in docs/M0_STATUS.md; raw data in `runs/m0-pipeline-check/edge/`; verdict,
summary and figure regenerate via
`experiments/e0_plasticity/analyze_m0_runs.py`.

- **H1 (structural entropy) PASSES: 0.471 >= 0.40.** planner H(v)=2.197 bits,
  worker H(v)=1.594 bits, over 70 real nodes / 6 completed workflows. Observed
  plan widths {0,1,2,3,8} from one harness -- the model genuinely varies.
- **H2 (zeta/p_bar > 5) FAILS: best 0.96.** zeta measured on `e2-medium`:
  1.515s (0.5B) and 37.509s (1.5B). p_bar measured: 26.1s and 39.1s. The
  failure is a property of the CPU regime -- p_bar is floored by ~15 tok/s CPU
  throughput -- not of agent behaviour, and no number of extra CPU tasks can
  move it.
- **OVERALL: FAIL**, on the second conjunct only.

Consequence: the CPU tiers cannot exercise Theorem 1's interesting regime.
Running M7 there and reporting it as a test of Theorem 1 would be measuring at
zeta/p_bar ~ 1 while describing it as zeta/p_bar > 5. Do not do that.

**GPU validation session (cost_model.md sec 7) is APPROVED and IN PROGRESS**
as the designed test of that diagnosis: 7B on a T4 Spot node, same llama.cpp
serving stack so hardware and model size are the only variables that change.
`enable_gpu_pool=true` applied; `cloud-gpu` pool exists at min_nodes=0.
PREEMPTIBLE_NVIDIA_T4_GPUS quota is 1, so no quota-increase request was needed.

### Infrastructure/tooling added for M0
- `agents/` -- real LangGraph harness (planner/worker/tool/verifier/aggregator),
  schema-constrained decoding, STF emission with `is_synthetic=False`.
- `agents/fetch_tasks.py` + 400-task corpus from GSM8K (MIT) and HotpotQA
  (CC BY-SA 4.0), source SHA256s recorded. NOTE: the canonical HotpotQA host
  (curtis.ml.cmu.edu) is dead; the HuggingFace mirror is used instead.
- `serving/Dockerfile` (CPU) and `serving/Dockerfile.gpu` (CUDA), both with a
  build-time `llama-server --version` guard -- a missing runtime library
  otherwise surfaces only as a 900s health-check timeout on a billable node.
- `serving/run_m0.py` -- tier entrypoint: fetch + sha256-verify models, measure
  real zeta, run the harness, upload results. GCS with upstream fallback.
- `infra/k8s/m0-job.yaml.tmpl`, `scripts/run_m0_tier.sh`, `cloudbuild*.yaml`.
- `scripts/package_run_bundle.py` -- stamps git SHA into the shipped bundle,
  because run machines are not git checkouts and the manifest would otherwise
  silently record a blank provenance field.

## Not done -- needs real GCP access (see docs/M0_STATUS.md for why)
- M0 real plasticity measurement (network-blocked in this sandbox).
- M2 real Expansion Oracle (GNN + real conformal wrapper) -- no real trace
  data to train on yet.
- M3 real ARB (Kubernetes scheduler plugin / extender) -- needs a live cluster.
- M4 SCL deployed against in-cluster Postgres (SQLite proxy is complete and
  passing; swapping the backend should not change any test's expectations,
  per commit_log.py's design).
- M5 VDE cross-tier replica placement on real hardware.
- `serving/`: real llama.cpp container images, model loader.
- `agents/`: real LangGraph-instrumented harness.
- `terraform validate`/`plan` against the real provider (only syntax-checked
  so far).

## Next action for whoever picks this up
1. ~~Get GCP billing linked.~~ DONE -- `${GCP_PROJECT}`.
2. ~~`make setup && make test`.~~ DONE -- 40/40 pass.
3. ~~`terraform validate` with real credentials.~~ DONE -- valid, and planned.
4. ~~`terraform apply`.~~ DONE -- 19/19 resources up, state in GCS.
   REMAINING HUMAN ACTION: switch on BigQuery billing export in the Cloud
   Console (Billing -> Billing export -> BigQuery export -> Edit settings ->
   project `${GCP_PROJECT}`, dataset `billing_export`). There is no gcloud
   or Terraform surface for this setting, and `cost_guard.py` exits 2 (ABORT)
   until it exists AND has populated, which takes up to ~24h.
5. Build `agents/harness.py` (M0 sec 0.6): LangGraph instrumented against the
   STF schema, serving GGUF models via llama.cpp so it shares the code path
   `scripts/measure_zeta.py` already assumes. Containerised via Cloud Build,
   run on the edge/regional tier pools -- NOT on the operator's laptop.
6. Run M0 for real -- the gate. Everything downstream depends on its verdict.
   Note `experiments/e0_plasticity/compute_plasticity_stats.py` currently
   evaluates only the H1 half of the gate (>=40% of nodes with H(v) > 1 bit);
   the second conjunct (measured zeta/p_bar > 5 on at least one tier) has no
   code path joining `configs/models.yaml` to the verdict yet.

---

## Session 2026-08-27 -- M3, M5 and M7 closed; every figure now regenerates

This session closed the three items `paper/RESULTS.md` listed as not done, and
filled the figure-regeneration gap. Total GCP spend for the session was well under
$1; the only new resource was a temporary scale-up of the EXISTING regional
node pool (already in `docs/service_map.md`).

### M3 -- the prewarm controller now exists and runs
- `src/mitosis/arb/controller.py`: reconciles `ArbDecision`s onto a cluster
  behind a `PrewarmBackend` protocol, so the logic is testable at $0.
- `src/mitosis/arb/k8s_backend.py`: the real backend, Kubernetes REST + a
  gcloud token. No kubectl, no Cloud Shell (both previously unreliable here).
- `tests/test_arb_controller.py`: 16 tests including every failure path.
- `experiments/e9_m3_controller/`: LIVE run. Idempotent create, orphan
  reconcile and the gamma cap all verified against a real API server.
  Provisioning-path zeta measured: 11.6s (0.5B) / 18.7s (1.5B).

### M5 -- the netem contract is applied and calibrated
- `src/mitosis/vde/netem.py` + `tests/test_netem.py` (6 tests).
- `experiments/e10_netem_live/`: all three declared links applied with
  `tc netem` on a real node, each qdisc confirmed, **worst error 0.21 ms
  (0.74%; an earlier 0.14 ms included the baseline delay)**. Baseline 0.057ms before / 0.055ms after -- no residual qdisc.
- Resolves the netem half of THREATS #6. Does NOT make the tiers real.

### M7 -- hardware cross-check
- `experiments/e11_hw_crosscheck/`: both policies run for real. 20 runs over
  10 valid sequences (2 excluded -- see below).
- **Median |relative error| 7.8%**, and the simulator OVER-predicts, so §5's
  simulated speedups are an upper end rather than a centre. Reported as such.
- Measured zeta/p_bar on hardware 6.23; zeta is heavy-tailed (median 8.9s,
  p90 75.5s), which is the RAC tail argument observed in the provisioning
  path rather than assumed.

### Two measurement defects found and fixed (both now in THREATS)
- **#13** A Spot preemption mid-run left `nodeName`-pinned Pods permanently
  unschedulable, and nothing checked, so five tasks x 600s produced ~3030s
  "makespans". Now detected via `node_exists()`; the run aborts cleanly and
  keeps the sequences completed beforehand.
- **#14** A reactive arm whose every completion had FAILED yielded an apparent
  **3.37x speedup for HORIZON**. Sequences with any failed completion are now
  excluded from every statistic, and the exclusion count is always reported.

### Figure regeneration is now enforced, not just stated
- Five experiments (e3, e4, e5, e7, e8) had raw data but no figure. All five
  now have `analyze_and_plot.py`, plus a sixth for e11.
- `scripts/regenerate_figures.py` discovers and runs every one;
  `--check` verifies each committed figure still rebuilds byte-identically.
  `make figures` / `make figures-check` call it. The old target named only
  e1 and e2, so six experiments sat outside that loop entirely.
- Every generated figure reproduces the numbers already in RESULTS.md.

### A third model class was staged
`smollm2-360m-instruct-q8_0.gguf` (386MB, sha256 `48ab3034...`), via
`scripts/stage_model.py` run INSIDE the cluster. Needed because with only two
classes and residency capacity 2, eviction never occurs and the cross-check
would have been degenerate.

### Still open
1. ~~**CDP**~~ -- RESOLVED 2026-08-27 by removal. No specification existed
   anywhere in the repo, so the empty package was deleted and the acronym
   dropped from the project vocabulary rather than a meaning being invented
   for it. MITOSIS as evaluated has FIVE components. See THREATS #15.
2. **The manuscript** -- RESULTS.md has every number and every figure; the
   paper prose (abstract, intro, related work, method, discussion) is unwritten.
   This is now the largest remaining task.
3. **Billing export** -- still not armed, so `cost_guard.py` has never run
   against real spend. Console-only action.
4. M3 remains a controller, not a scheduler plugin (METHODOLOGY sec 4).
