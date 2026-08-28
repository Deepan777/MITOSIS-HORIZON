# M2-M7 plan (approved 2026-08-26)

Written after M0 passed, because M0's measurements change what M7 can even
test. Supersedes the milestone ordering in the original prompt pack.

## The finding that reshapes M7

M0 measured zeta/p_bar on every tier this project can afford:

| tier / model | measured zeta/p_bar |
|---|---|
| 7B on NVIDIA T4 | **9.69** |
| 1.5B on e2-medium | 0.52 - 2.43 |
| 1.5B on T4 | 1.13 |
| 1.5B on e2-standard-4 | **0.25** |

`docs/cost_model.md` sec 2 says "M7 full evaluation matrix stays on the CPU
tiers regardless". That is no longer defensible. Theorem 1 says
structure-oblivious scheduling is Omega(min(k, zeta/p_bar))-competitive, and
`experiments/e1_zeta_sweep` already quantifies what that means in practice:

| zeta/p_bar | oblivious / HORIZON (E1, measured) |
|---|---|
| 0.1 | 1.06x -- indistinguishable |
| 1.0 | 1.5 - 1.75x |
| 5.0 | 3.9 - 4.8x |
| 25 | 15 - 18x |

Running M7 on CPU tiers means running at zeta/p_bar ~ 0.25-2.4, where the
predicted advantage is at or near noise. It would produce a null result that
says nothing about the theory, and any reviewer who reads E1 would ask why the
evaluation was run outside the regime the theorem is about.

**Decision (approved): M7's headline matrix runs on the GPU tier (7B,
zeta/p_bar = 9.69). The CPU tiers are retained as a deliberate LOW-zeta/p_bar
contrast arm.** The contrast is a feature, not a concession: the theory
predicts both where the method helps and where it does not, and showing both
is stronger evidence than showing only the favourable case.

This overrides CLAUDE.md golden rule 3's "do not use GPU for M7" with explicit
human approval. Projected additional GPU spend ~USD 7.50 (~50 GPU-hours at
Spot rates), against ~USD 56 of remaining headroom.

## Budget position

Spend to date is approximately **USD 0.75 (~Rs.65)**, by inventory: ~48h
system node, ~12h edge, ~2h regional, ~1.5h GPU, plus persistent disks.
`scripts/cost_guard.py` has never been able to arm because the BigQuery
billing export is a Console-only setting that has not been switched on, so
every figure in this section is an estimate from resource inventory, not a
billing read. That gap should be closed before M7, which is the first
milestone whose spend is large enough to need real verification.

## Milestones

### M2 -- Expansion Oracle (unblocked: M0's corpus is its training data)
Predict a node's expansion from its context, wrapped in a conformal procedure
that yields calibrated `epsilon` and `delta` -- the two quantities Theorem 2's
bound is stated in terms of.

**Data reality:** the corpus is 3,130 nodes / 213 workflows. That is small.
A GNN trained on 213 workflows would invite justified skepticism, so the plan
starts with a conditioned empirical predictor plus split conformal
prediction -- a method whose guarantees hold at this sample size -- and only
escalates if held-out calibration justifies it. Reporting the simpler model
honestly beats reporting a deep one that the data cannot support.

Must satisfy the existing `sim/predictor.py::Predictor` protocol so
`HorizonScheduler` is unchanged when the synthetic predictor is swapped out.
Cost ~USD 0. Risk low.

### M4 (remainder) -- SCL against real Postgres
Deploy Postgres in-cluster, repoint `scl/commit_log.py`, re-run the existing
1,920-run crash-injection suite. `commit_log.py` was written for this swap, so
no test expectation should change. Cost < USD 1. Risk low. Best
effort-to-credibility ratio available.

### M6 -- Baselines (golden rule 10: equal engineering effort)
`sim/schedulers.py` already has StructureObliviousLRU, PrewarmAllOracle and
HorizonScheduler. Needs real-system baselines: default kube-scheduler, LRU
model cache, static prewarm, reactive autoscaling. Shares M7's runs.

### M3 -- ARB (largest engineering piece)
A full kube-scheduler plugin is the ambitious form. The pragmatic form is a
CONTROLLER that pre-warms model servers on tier nodes from EO predictions --
the same mechanism, far less invasive, and testable without displacing
kube-scheduler. Cost ~USD 1-2. **Highest risk of any milestone.**

### M5 -- VDE cross-tier replication
Needs real inter-tier latency, but golden rule 1 pins the project to one zone
(~0.1ms node-to-node). THREATS_TO_VALIDITY #6 already commits to emulating WAN
latency with `tc netem` and saying so plainly in the paper.
**Decision (approved): emulation, stated as such.** Cost ~USD 1.

### M7 -- Evaluation matrix
Design already corrected in `cost_model.md` sec 4 -- leave-one-out ablations
(15 configs x 10 seeds ~ 150 runs) + gamma sweep (40) + delta sweep (30) +
zeta/p_bar cross-check (20) ~ 230-250 runs. Only the HARDWARE changes, per
the decision above.

## Order

1. **M2** -- unblocked, no infrastructure, feeds everything downstream
2. **M4-rest** -- quick, mechanical, high credibility
3. **M6** -- baselines before evaluation, so fairness is structural
4. **M3** -- the hard one; needs M2
5. **M7** -- needs M2 + M3 + M6
6. **M5** -- independent, slots anywhere

This is multiple weeks of work with checkpoints, not one sitting. M3 alone is
substantial.
