# MITOSIS full-project cost model (₹5,000 / ~US$57 hard cap)

Status: **projection**, built from published GCP pricing *patterns*, not a live
quote. Every `$/hr` figure below is marked `[VERIFY]` — run
`gcloud compute machine-types list` and the
[pricing calculator](https://cloud.google.com/products/calculator) before the
first real spend, and re-check `scripts/cost_guard.py`'s live billing read
against this table after the first day of runs. Do not trust this document
over the Billing API.

This supersedes the infra-only estimate in the original prompt pack: it prices
the **entire M0–M9 lifecycle**, not just idle cluster cost, and it fixes one
real design flaw in the original M7 wording (see §4).

## 0. Currency -- read before comparing any number in this document

**The billing account is INR-denominated** (`gcloud billing accounts describe
01DE36-C4A59E-F6ECE6` -> `currencyCode: INR`). Two things follow, and both bit
this project on 2026-08-19 before the first experiment ran:

1. **The Budgets API rejects a mismatched currency outright.** `terraform apply`
   failed with a bare `Error 400: Request contains an invalid argument` on the
   budget resource, because the module hardcoded `currency_code = "USD"`. There
   is nothing in the error naming currency as the cause.
2. **`scripts/cost_guard.py` reads `cost` from the BigQuery billing export,
   which is in account currency.** Comparing that INR figure against a cap of
   `57` would have aborted every experiment at ~Rs.46 of real spend (~US$0.55)
   while appearing to work perfectly -- the guard would have looked like it was
   guarding a $57 cap and actually been guarding a Rs.57 one.

**Resolution: everything is account-native. No exchange rate is applied
anywhere in this project.** The cap is **Rs.5,000** (the `~Rs.5,000` figure
CLAUDE.md already quotes alongside US$57), the Terraform budget is
`monthly_budget_amount = 5000` / `budget_currency_code = "INR"`, and
`cost_guard.py` takes `--cap 5000 --currency INR` and **verifies the export's
own `currency` column matches, aborting on mismatch rather than converting**.
An assumed FX rate is precisely the sort of plausible-looking number CLAUDE.md
rule 6 forbids, so there isn't one.

USD figures below are retained as the original planning estimates and are
useful for reasoning about GCP list prices, which Google publishes in USD.
Treat them as indicative; the enforced cap is the INR one.

## 1. What's actually free

| Item | Free allotment | Covers |
|---|---|---|
| GKE cluster management fee | $74.40/month credit, zonal/Autopilot only | ONE zonal cluster, unlimited uptime, $0 |
| Compute Engine | 1× `e2-micro`, us-central1/west1/east1, 30GB PD | a bastion/collector box, not the tiers |
| Cloud Storage | 5GB-months regional, 5,000 Class A + 50,000 Class B ops/mo | most of the STF corpus + models if kept lean |
| Artifact Registry | 0.5GB | roughly one slim image; budget for overflow (§3) |
| BigQuery | 10GiB storage + 1TiB queries/month | the entire STF corpus, comfortably |
| Cloud Build | 2,500 build-min/month, `e2-standard-2` | all image builds |
| Same-region GCS↔GCE traffic | free | model weight pulls, IF bucket and nodes are both `us-central1` |

**The single biggest cost lever is staying in one region.** Every service map
entry in `CLAUDE.md` is `us-central1` for exactly this reason — cross-region
egress is the classic way a small project silently burns its budget.

## 2. Compute — Spot node-pool hours, by milestone

`[VERIFY]` indicative Spot rates, `us-central1`, typical 60–91% off on-demand:

| Machine type | Tier | Est. Spot $/hr |
|---|---|---|
| `e2-small` (cluster system pool) | — | ~$0.005 |
| `e2-medium` | edge | ~$0.010 |
| `e2-standard-4` | regional | ~$0.040 |
| `e2-standard-8` | cloud | ~$0.080 |

| Milestone | What runs | Est. node-hours | Est. $ |
|---|---|---|---|
| M0 plasticity gate | ~2,000 short agent-workflow runs, edge+regional tiers, tiny GGUF models | ~10–12 hr blended | **$0.20–0.30** |
| M1 theory validation | pure `simpy`, **no GCP at all** | 0 | **$0.00** |
| M2 Expansion Oracle training | <20M-param GNN, CPU, `cloud` tier | ~4–6 hr | **$0.30–0.50** |
| M3/M4 integration (ARB reservations, SCL crash-injection on real Postgres-in-cluster) | intermittent, all tiers | ~15–20 hr | **$0.80–1.50** |
| M6 baselines | reuse M0/M7 runs, no separate line item | — | — |
| M7 full evaluation matrix | see §4 — **tightened**, ~230 runs | ~50–60 hr blended | **$2.50–4.00** |
| M8 scale-out | pure simulation, **no GCP at all** | 0 | **$0.00** |
| Cluster system pool, idle-but-up | 1×`e2-small`, if left running continuously across a multi-week project instead of scaled to zero between sessions | up to ~500 hr | **$0.00–2.50** (skip this row entirely by running `make down --nodepools-only` between sessions; see §5) |
| **Compute subtotal** | | | **≈ $4–9**, worst case ≈ $12 |

*This subtotal is CPU tiers only. The GPU validation session is a deliberate
one-off spot-check, not part of the milestone matrix -- it is priced
separately in §7 and folded into the grand total in §6.*

## 2.1 Persistent disk -- the line item the original tables missed

`terraform plan` against the real provider (2026-08-19, first run with real
credentials) showed `disk_size_gb = (known after apply)` on all four node
pools: nothing in the IaC constrained boot disks, so **GKE's own default of
100GB pd-balanced per node** would have applied.

Persistent disk is billed **independently of Spot discounting** -- a Spot VM
gets 60-91% off the *VM*, and 0% off its disk. `[VERIFY]` at ~$0.10/GB-month
for pd-balanced and ~$0.04/GB-month for pd-standard, that default worked out to:

| Node | Default disk cost | Its own Spot VM cost | Ratio |
|---|---|---|---|
| `system` pool, **always on** (min=max=1) | ~$10.00/month | ~$3.60/month | disk is **2.8x the VM** |
| any tier node, per 10 node-hours | ~$0.14 | ~$0.10-0.80 | comparable to compute |

On a $57 total cap, the always-on system node's *disk* alone would have been
~$10/month -- more than the entire designed CPU-tier compute spend in sec 2,
and invisible in every table above it.

**Fixed in the IaC (not by remembering to check):** every pool now pins
`disk_type = "pd-standard"` and an explicit `disk_size_gb` -- system 20GB,
edge 30GB, regional 30GB, cloud 50GB, GPU 100GB. Revised cost:

| Item | Before | After |
|---|---|---|
| `system` pool disk, per month | ~$10.00 | **~$0.80** (and the 30GB-month pd-standard free tier may absorb it entirely) |
| tier node disk, per 10 node-hours | ~$0.14 | ~$0.04 |
| **Saved over a 6-week project** | | **~$14** |

**A correction to sec 2's own table:** the row that says the idle-cluster cost
can be skipped "entirely by running `make down --nodepools-only`" is not
achievable as the IaC is written. The `system` pool is `min_node_count = 1`,
so the cluster autoscaler will never remove it, and `make down` only deletes
Jobs and Pods. One node is genuinely needed while experiments run (the tier
pools carry a `mitosis.tier` NoSchedule taint that kube-system pods do not
tolerate), so the honest figure is **~$3.60/month VM + ~$0.80/month disk for
as long as the cluster exists**, not $0. **Now fixed:** the system pool's floor is the `system_min_nodes` variable
(default 1), and `make down` applies `-var system_min_nodes=0`, so an idle
cluster really does cost $0 -- only the zonal control plane remains, and the
$74.40/month GKE credit covers that regardless of uptime. Put it back to 1
(`make up`) before running experiments.

## 3. Storage, images, queries

| Item | Est. size | Est. $/month |
|---|---|---|
| GCS: 3 GGUF models (0.5B/1.5B/3B, Q4_K_M) | ~3–4GB | ~$0.00–0.02 (mostly under free tier) |
| GCS: STF trace corpus (Parquet, partitioned) | ~1–2GB for the full M0+M7 corpus | ~$0.00 (under free tier combined with above only if total ≤5GB — likely slightly over) |
| Artifact Registry: llama.cpp CPU image + Python base image | ~1.5–2GB total, 2 tags kept | ~$0.15–0.20 |
| BigQuery storage + queries | well under 10GiB / 1TiB | $0.00 |
| **Storage subtotal** | | **≈ $0.20–0.30/month** |

Mitigation already encoded in the repo: Artifact Registry cleanup policy keeps
only the latest 2 image digests; the STF loader writes Parquet (columnar,
compressed) rather than raw JSON to BigQuery/GCS.

## 4. The M7 fix — why "full ablation lattice" as originally worded was wrong

The original prompt pack listed the M7 ablation lattice as a set of axes
(`EO off · ARB off · SCL off · VDE off · RAC off · barriers off · γ∈{5} ·
δ∈{3} · ζ/p̄∈{5}`) without saying explicitly that these are **independent
one-at-a-time sweeps**, not a full cross product. Read literally as a full
factorial (2⁶ ablation combinations × 5 × 3 × 5 parameter combinations × 10
seeds) that's **~48,000 runs** — not affordable at any budget in this project
and not scientifically sensible either (most of that grid is uninformative).

**Corrected design, now reflected in `configs/experiments/`:**

- **Ablations** (leave-one-out): full MITOSIS + 6 single-component-off variants
  + 8 baselines = 15 configs × 10 seeds × small workflow batches ≈ **150 runs**.
- **γ sweep**: 5 values × 10 seeds, reusing the full-MITOSIS ablation config as
  one of the 5 points ≈ **40 additional runs**.
- **δ sweep**: 3 values × 10 seeds ≈ **30 additional runs**.
- **ζ/p̄ sweep**: done in **simulation** (M1, e1_zeta_sweep), $0. Only 1–2
  points are cross-checked on the real testbed to validate the simulator
  against hardware (M8's calibration requirement) — **~20 runs**.

Total real-hardware runs for M7: **≈ 230–250**, matching the compute estimate
in §2. This is the design actually implemented in this repo's
`experiments/e6_ablations/` — treat the original pack's M7 prose as superseded
by this section.

## 5. Two operational choices that matter more than any single price

1. **Between work sessions, scale node pools to zero; you do not need to
   destroy the cluster.** The $74.40/month GKE credit is a flat monthly
   amount that covers one continuously-running zonal cluster's control plane
   regardless of how long it's been up — it is the **node pools** (Spot VMs)
   that cost money, and those already scale to `min-nodes=0`. Destroying and
   recreating the cluster is *not* necessary for cost control and adds
   Terraform churn; `make down` should default to `terraform apply` with node
   pool sizes forced to 0, with a separate `make destroy` for a full teardown
   if the project pauses for an extended period.
2. **Batch experiment runs.** Cold-starting a Spot node + pulling a model +
   running one workflow, repeated 230 times independently, pays queue and
   model-load overhead 230 times. `experiments/e6_ablations/` batches many
   workflow instances per node-up event (matching the "one substrate, many
   workflows" batching already used in `e1_zeta_sweep`'s design intent) — this
   is the difference between the §2 estimate and a naive per-run figure that
   would be 3–5x higher.

## 6. Bottom line

| | Estimate |
|---|---|
| Designed (planned) total spend, CPU tiers (§1-§5) | **≈ $5–12** |
| Plus: one bounded GPU validation session (§7) | **≈ $0.30–2** |
| Designed (planned) total spend, all-in | **≈ $6–14** |
| With realistic overrun buffer (re-runs after Spot preemption, debugging, extra seeds) | **≈ $20–32** |
| Hard cap (`scripts/cost_guard.py` aborts above 80% of this) | **$57** |
| Unallocated safety margin even in the pessimistic case | **≈ $25–37** |

The plan comfortably clears the original "cut scope if projection exceeds $45"
gate from the prompt pack, even after folding in the GPU validation session —
GPU access did not raise the budget, it just spends a few more dollars of the
same existing headroom on a more realistic validation point (§7). The real
risk to the budget is not any single experiment — it's **forgetting to scale
down** and **cross-region traffic**, both addressed structurally in §1 and
§5, not by hoping to remember. The GPU pool adds one more version of that
same risk: a T4 Spot node left running after the validation session burns
budget far faster than any CPU tier -- see the operational note in §7.

## 7. GPU validation session (single, bounded, opt-in)

Billing is confirmed off the free-trial restriction that used to forbid GPU
attachment outright, so GPU is now genuinely usable -- but golden rule 3 in
`CLAUDE.md` keeps it as a small, deliberate carve-out inside the *same* $57
cap, not a reason to widen scope. This section is what that rule points to.

**Trigger:** `terraform apply -var enable_gpu_pool=true`, plus explicit human
go-ahead (this is one of the "stop and ask" items in `CLAUDE.md`). Not part
of the automated M7 matrix -- it is run once, by hand, deliberately.

**What it validates, and nothing more:** that HORIZON's anticipatory
reservation mechanism (Theorem 1/2 behavior) still holds qualitatively at a
realistic model size, not just on the tiny CPU-tier GGUF models used
everywhere else in this repo. It is a spot-check against one real data point,
not a re-run of the evaluation matrix -- the full ablation/γ/δ sweeps in §4
stay on CPU tiers, because the theorems are about setup cost ζ, not raw
FLOPs, and a 230-run matrix at GPU rates would spend the whole budget for no
added scientific evidence.

| Item | Estimate |
|---|---|
| Node pool | `nodepool_gpu`: 1x `n1-standard-4` + 1x `nvidia-tesla-t4`, Spot, `us-central1-a`, `max_nodes=1` |
| Est. Spot $/hr, host + accelerator combined | `[VERIFY]` ~$0.12–0.20/hr |
| Session length | 2–3 hr: model pull, warmup, one small batch of real HORIZON-scheduled workflow runs, teardown |
| Model | one 7B open-weight model via vLLM, quantized (e.g. AWQ/int4) to fit the T4's 16GB |
| Model egress | ~$0 if pulled once into the same-region `us-central1` bucket first (§1), then served from there |
| **Est. session cost** | **$0.30–0.60** compute, +$0–0.10 incidental |
| **Projected total with restart/debugging margin** | **under $2 — comfortably under the "$5" ceiling in CLAUDE.md golden rule 3** |

**Operational notes -- read before running this session:**

1. Scale the GPU pool up only for the session itself, then
   `terraform apply -var enable_gpu_pool=false` (or force `max_nodes=0`)
   immediately after. Unlike the CPU tiers' idle-but-up discussion in §5,
   there is no acceptable "leave it up between sessions" version of this for
   GPU -- a T4 Spot node is the single fastest way to blow this budget.
2. Run `scripts/cost_guard.py` with a fresh billing snapshot both immediately
   before AND immediately after this session, not just before -- GPU Spot
   preemption/restart behavior is less predictable than the CPU tiers, so
   treat this one session as higher-variance than everything else in this
   document.
3. If actual post-session billing exceeds $5, stop and tell the human before
   running it again -- this is the existing "any run projected > $3" rule in
   `CLAUDE.md`, applied explicitly here because GPU is new and unproven in
   this project.
4. This session's results get their own manifest and an explicit note in
   `docs/PROJECT_STATUS.md` and `docs/THREATS_TO_VALIDITY.md` (golden rules 7
   and the "update as you go" rule) -- one real GPU data point should never
   be silently generalized into "GPU-validated" claims about the full matrix.
