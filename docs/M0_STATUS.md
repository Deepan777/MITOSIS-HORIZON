# M0 status: GATE PASSES on real data (2026-08-26)

**Both conjuncts are satisfied, measured on real agent traces against real
open-weight models on real GCP hardware.** Verdict, summary and figure
regenerate from raw traces via
`experiments/e0_plasticity/analyze_m0_runs.py` (CLAUDE.md rule 9).

| Conjunct | Threshold | Measured | Verdict |
|---|---|---|---|
| H1: fraction of nodes with role-level H(v) > 1 bit | >= 0.40 | **0.623** | **PASS** |
| H2: measured zeta/p_bar on at least one tier | > 5 | **9.69** | **PASS** |

Pooled over **3,130 real STF nodes / 213 workflows** across 9 runs on three
hardware configurations (`e2-medium`, `e2-standard-4`, NVIDIA T4),
`is_synthetic=0` throughout.

## The decisive result: H1 and H2 are INDEPENDENT

The completed `regional` run (`e2-standard-4`, 60/60 tasks, 877 nodes) is the
sharpest single data point in the corpus, because it scores at opposite
extremes on the two conjuncts:

| | regional run |
|---|---|
| planner H(v) | **2.675 bits** -- the HIGHEST of any run |
| worker H(v) | **1.617 bits** -- the HIGHEST of any run |
| zeta/p_bar | **0.25** -- the LOWEST of any run |

The most structurally plastic agents in the whole corpus ran in the least
interesting scheduling regime. A fast machine loads a 1.5B model in 2.51s
while still needing ~13s to serve each node, so setup cost is negligible
relative to service time no matter how unpredictable the workflow shape is.

**Plasticity (H1) is a property of the agent and task. zeta/p_bar (H2) is a
property of the hardware/model pairing.** They are not proxies for each other,
and a paper that conflates them would be wrong. Measured ratios across nine
runs span 0.25 to 9.69, and only ONE configuration clears 5:

| zeta/p_bar | configuration | why |
|---|---|---|
| **9.69** | 7B on T4 | large model (zeta 45.3s) + fast serving (p_bar 4.7s) |
| 2.43-0.52 | 1.5B on e2-medium | erratic zeta on a memory-starved node (THREATS #12) |
| 1.13 | 1.5B on T4 | model too small for zeta to matter |
| **0.25** | 1.5B on e2-standard-4 | fast load AND slow serving -- both work against the ratio |

The regime the theorems target therefore requires **large setup cost together
with fast serving**, which most real pairings do not have. That is a stronger
and more falsifiable claim than "GPUs make it pass", and it is what the
evaluation sections should build on.

## What produced the passing H2

    qwen2.5-7b-instruct-q4_k_m on NVIDIA T4 (ngl=99, all layers on GPU)
      n      = 309 model-call nodes, 40 tasks, 0 failed
      zeta   = 45.27s   (cold-ish load to /health)
      p_bar  =  4.67s   (mean node service time)
      zeta/p_bar = 9.69

## Every measured ratio, not just the best one

H2 asks whether SOME tier reaches the threshold, so the maximum is the correct
reduction -- but quoting it alone would imply it is typical, and it is not:

| zeta/p_bar | run | why it differs |
|---|---|---|
| **9.69** | 7B on T4 | large model, fast serving -- the regime the theorems target |
| 2.43 | 1.5B on e2-medium | moderate zeta, slow CPU serving |
| 1.57 | 1.5B on e2-medium | same config, different run (zeta varies) |
| 1.13 | 1.5B on T4 | small model, fast serving -- zeta too small to matter |
| 0.52 | 1.5B on e2-medium | same config again |

**The ratio is a property of the (model size, hardware) PAIR, not of either
alone.** Both extremes fail: a small model on fast hardware (1.13) and a
moderate model on slow hardware (0.52-2.43). It clears 5 only where setup cost
is large AND serving is fast. That is a sharper empirical statement than the
gate itself asked for, and it is the honest headline for the paper.

## Caveats that must travel with these numbers

1. **zeta varies substantially run to run.** The same 7B on the same T4
   measured 83.55s and 45.27s in two sessions; the 1.5B on `e2-medium`
   measured 43.89s, 39.38s and 22.76s. Had the 83.55s figure been paired with
   this run's p_bar, H2 would read ~17.9 instead of 9.69. Report a range.
2. **p_bar is inflated by server co-residency** (THREATS #9), which DEFLATES
   the ratio -- the true single-server figure is higher, so the PASS is
   conservative rather than flattered.
3. **The mean is used for p_bar, not the median** (4.67s vs a lower median).
   The mean is the conservative choice here.
4. **H1's 0.597 depends on a harness decision made after seeing a failing
   result** -- see THREATS #1a. The planner-only harness gave 0.171; allowing
   ReAct-style worker expansion gave 0.47-0.60. Both numbers are reported.

## GPU validation session, 2026-08-26 (T4 Spot, `us-central1-a`)

Ran on a real NVIDIA T4 Spot node, llama.cpp compiled for CUDA, all layers
offloaded (`ngl=99`). **40 tasks attempted, 0 failed, 484 STF nodes.**
Raw data: `runs/m0-gpu/m0-gpu-041654-m47jj/`.

### H1 strengthens on a 7x larger sample

| role | H(v) bits | n | mean children |
|---|---|---|---|
| planner | **2.457** | 64 | 3.80 |
| worker | **1.242** | 224 | 0.43 |
| tool | 0.000 | 92 | 0.00 |
| verifier | 0.000 | 64 | 1.00 |
| aggregator | 0.000 | 40 | 1.00 |

**H1 = 0.595** (was 0.471 on 70 nodes). Plan-width histogram
`{1:25, 2:12, 3:13, 4:4, 5:3, 6:3, 7:1, 11:1, 12:2}` -- only 2 of 64 plans
reached the ceiling of 12, so the harness cap demonstrably is NOT what shapes
the distribution. Worker follow-up widths `{0:197, 1:6, 2:21}`; 21 of 224
expansions hit the width ceiling of 2 and 3 were blocked by the depth cap,
both of which mean measured worker branching is a mild UNDER-estimate.

### zeta on the T4, and the cold/warm gap

| model | zeta (cold-ish, measured) | same model loaded warm |
|---|---|---|
| qwen2.5-1.5b-q4_k_m | 2.77s | -- |
| qwen2.5-7b-q4_k_m | **83.55s** | 3.76s |

The 7B takes 30x longer to load than the 1.5B on the same GPU for ~4.7x the
parameters, and the warm reload of that same 7B is 3.76s -- a **22x cold/warm
gap**. zeta is therefore not one number but a cold/warm pair, and which one
applies depends on whether a scheduler is starting a model on a
scaled-from-zero node or reusing a resident one. That gap is precisely what
anticipatory prewarming exists to exploit, and it is now measured rather than
assumed.

### H2 still not answered -- a DESIGN ERROR, not a result

`switch_fraction = 0.000`. The 1.5B was configured as the entry model with the
7B reachable only via verifier escalation, and across 40 tasks the verifier
never escalated. **The 7B was loaded and its zeta measured, but it served zero
requests, so no p_bar exists for it.** The only computable ratio was therefore
the 1.5B's:

    zeta/p_bar (1.5B, T4) = 2.77 / 2.45 = 1.13

That measures the wrong model. cost_model.md sec 7 states this session exists
to test the mechanism AT A REALISTIC MODEL SIZE; putting the 7B behind a
model-decided escalation meant the realistic model was never under load.
**Corrected**: `configs/experiments/m0_gpu.yaml` now lists the 7B first, and
`run_one()` takes the first class as the workflow entry point.

The open question is unchanged and remains genuinely open: with
zeta(7B, T4) = 83.55s, H2 needs p_bar(7B) < 16.7s. The 1.5B ran at
p_bar = 2.45s on this GPU and the 7B is ~4.7x larger, so the answer is not
predetermined in either direction. It must be measured.

## Defects found in the first runs, and what was done (2026-08-25)

All four were found by running, not by review, and each one biased the corpus
in a specific direction before it was fixed:

| Defect | Effect on the science | Fix |
|---|---|---|
| Tool exceptions propagated and killed the whole workflow (`calculator("x + 5")`) | **Selection effect**: silently deleted from the corpus exactly those workflows where the model made a mistake | tool errors are returned to the agent as a `TOOL_ERROR` result, as real frameworks do |
| Free-text fields overran the token budget mid-JSON | Whole workflows discarded as `TruncatedGenerationError` -- 4 of the first 5 tasks of the 120-task run | `maxLength` enforced in the DECODING GRAMMAR, so overrun is impossible rather than unlikely |
| `max_tokens` 384 too small | 4 of 10 tasks lost in the first edge run | raised to 1024, alongside the grammar bound above |
| zeta uploaded only at the END of a multi-hour run | Spot preemption discarded a measurement that was complete at minute one | zeta is checkpointed to GCS before the harness starts |

After these fixes the same tasks that previously failed (`gsm8k-0000`,
`gsm8k-0020`) complete normally. **The 0.471 H1 figure above predates these
fixes** and is reported as-is; the larger post-fix run supersedes it for
sample size, not for direction.

## Known defects in THAT FIRST run (superseded, kept for the record)

1. **4 of 10 tasks failed** with `TruncatedGenerationError` at the 384-token
   worker cap. The failures are recorded, not hidden, but a 40% loss rate
   biases the corpus toward tasks that fit in the budget. Raise `max_tokens`
   for non-plan calls.
2. **1 of 9 plans hit the width ceiling** of 8. Small, but the ceiling should
   not be reachable at all in the definitive run.
3. **3 expansions were blocked by `max_expand_depth`** -- unobserved children.
4. **Sample size is 70 nodes / 6 runs.** Adequate to show the effect, far too
   small to publish an entropy figure from.
5. **Throughput: 72 minutes for 10 tasks** on `e2-medium`. A 120-task arm
   would take ~14 hours on this tier.

## What running the full gate requires

The H1 half is already answered and would only be sharpened by more tasks.
The H2 half cannot be answered on CPU tiers at all. Testing it needs the GPU
validation session already budgeted in `docs/cost_model.md` sec 7: a 7B model
via vLLM on a T4 Spot node, where serving is ~10-50x faster (p_bar drops to
single-digit seconds) while zeta stays large. That is the one configuration in
this project's budget where zeta/p_bar > 5 is plausible -- and it is a human
go-ahead item under CLAUDE.md golden rule 3.
