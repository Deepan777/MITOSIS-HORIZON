# MITOSIS-HORIZON

Research implementation and reproduction package for:

**Anticipatory Model Reservation for Runtime-Expanding Agentic Workflows on a
Cloud Substrate**
P. Deepanramkumar, A. Helen Sharmila.
School of Computer Science and Engineering, Vellore Institute of Technology,
Vellore 632014, Tamil Nadu, India.
Submitted to *Array*.

## Overview

Workflows driven by language-model agents create their own tasks: a parent's
generated output determines how many children exist and which model class each
requires, so a child is not a schedulable object while its parent is still
running. The information needed to prepare for that child, however, is fixed
earlier than the child itself. MITOSIS treats the parent's execution interval
as an *anticipation window* and establishes model residency inside it.
The paper asks when this pays, once tasks are already placed where their models
reside and wrong predictions are charged for. This repository contains the
implementation, the experiment harnesses, the raw result files, and the scripts
that produce the numbers and figures of the paper.

## Correction to earlier releases

Releases up to `artifact-v2.0` reported speedups of HORIZON over Belady's MIN of
1.07, 1.53 and 2.13, and over LRU of 1.06, 1.65 and 2.54, at $\rho$ = 0.25, 1.13
and 9.69. **These values are withdrawn.** The simulator (`src/mitosis/sim/engine.py`)
started a child at once even when its model was still loading, so the residual
setup time was not charged. Wrong predictions were too cheap, and the predictor's
error rates came from a different workload. With these faults corrected, the
ratios over LRU on the same workload with 165 workflows are 1.01, 0.97 and 0.95
(`experiments/e13_corrected_headline`). The old engine and the results of
`experiments/e6_ablations` and `experiments/e7_scale_sim` are kept unchanged for
the record. The simulation results of the paper use
`src/mitosis/sim/residency_engine.py`.

## Repository structure

```
src/mitosis/         Implementation: formal model, expansion oracle,
                     HORIZON broker, Kubernetes controller, commit log
analysis/            Shared statistical protocol and provenance manifests
experiments/         One directory per experiment: harness, raw results,
                     manifest, analysis and figure generation
tests/               Tests of the corrected simulator and the live driver
infra/live/          Creation and removal of the cluster of the live test
scripts/             Cloud staging and run helpers (GCP-parameterised)
configs/             Substrate and workload configuration
data/traces/         Agent trace corpus (derived: hashes and embeddings)
docs/                Methodology, threats to validity, cost model
```

## Environment

Python 3.11. No GPU is required for the simulation and analysis experiments.

```bash
python -m venv .venv
.venv/bin/pip install -e .            # Windows: .venv\Scripts\pip
.venv/bin/pip install -e ".[dev]"     # to run the test suite
```

Cloud experiments additionally need `pip install -e ".[gcp]"`, a Google Cloud
project, and a GKE cluster. Set `GCP_PROJECT` and `GCS_BUCKET` in the
environment; the published scripts carry these as parameters, not as literals.

## Datasets and model weights

**Neither is redistributed here.** The experiments draw tasks from the GSM8K
test split and the HotpotQA distractor development split, and serve four
quantised model classes (SmolLM2-360M at Q8\_0; Qwen2.5 at 0.5B, 1.5B and 7B at
Q4\_K\_M) through `llama.cpp` pinned to release tag `b10516`. Acquisition and
preparation instructions are in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md),
together with the SHA-256 digests the harness verifies before use.

What *is* included is `data/traces/`: the Structural Trace Format corpus of
3,130 agent expansions over 213 workflows. These records store a prompt hash
(`prompt_sha`) and a context embedding (`ctx_embedding`), not prompt or answer
text, so they are derived artefacts rather than dataset content.

## Reproducing the paper

`REPRODUCIBILITY.md` maps each research question to its script, inputs, seeds,
outputs and the figure or table it produces, and marks which require cloud
infrastructure. In summary:

| RQ | Question | Directory | Cloud? |
|---|---|---|---|
| RQ1 | Structural entropy and the setup-cost ratio $\rho$ | `e0_plasticity` | No (traces included) |
| RQ2 | Placement, anticipation and published schedulers | `e15_revision_suite` | No |
| RQ3 | When anticipation pays | `e15_revision_suite`, `e17_families` | No (recordings included) |
| RQ4 | Cap, oracle error and cluster size | `e15_revision_suite` | No |
| RQ5 | Oracle coverage and calibration | `e18_coverage` | No |
| RQ6 | Effects under crash and retry | `e3_sxo_crash`, `e16_effect_identity` | No |
| RQ7 | Live execution of branching workflows | `e14_live_branching` | **Yes** to run, no to analyse |

The tables of the paper are rebuilt from the committed raw data without a cloud
account:

```bash
python experiments/e15_revision_suite/tables.py OUTDIR
python experiments/e14_live_branching/analyze.py experiments/e14_live_branching/results_main OUTDIR OUTDIR
```

## Expected outputs

Simulation and analysis experiments are deterministic under their recorded
seeds and reproduce byte-identically; each figure script has a verification
mode that rebuilds the committed figure and compares it against the version in
the paper. Live-cluster experiments are wall-clock measurements on shared
preemptible capacity and are verified by qualitative invariants rather than
numerical equality.

## Reproducibility limitations

- **RQ7 requires GKE.** Provisioning latency and inter-tier emulation are
  wall-clock measurements and will differ between accounts, regions and days.
- **Tier separation is emulated** with `tc netem` inside one zone, calibrated
  to within 0.21 ms or 0.74% of the configured delay. It is not physical geographic separation.
- **Trace collection is not re-runnable as published**, because it requires
  model weights and the dataset splits, which are not redistributed.
- The edge-tier corpus is a truncated prefix (memory eviction ended collection
  at roughly 19–23 of 60 tasks per run), which biases pooled statistics; the
  paper states this.

## AI assistance

Parts of this implementation were written and debugged with assistance from
Claude (Anthropic). All code was reviewed by the authors, and every reported
result is produced by the reproducible pipeline in this repository rather than
by any assistant. See the manuscript's declarations for the corresponding
statement.

## License

MIT for the code in this repository. Third-party datasets and model weights
retain their own licences and are not redistributed here.
