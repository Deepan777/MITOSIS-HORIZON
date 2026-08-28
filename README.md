# MITOSIS-HORIZON

Research implementation and reproduction package for:

**Bounded Anticipatory Model Reservation for Runtime-Expanding Agentic
Workflows on a Cloud Substrate**
P. Deepanramkumar, A. Helen Sharmila.
School of Computer Science and Engineering, Vellore Institute of Technology,
Vellore 632014, Tamil Nadu, India.
Submitted to *Future Generation Computer Systems*.

## Overview

Workflows driven by language-model agents create their own tasks: a parent's
generated output determines how many children exist and which model class each
requires, so a child is not a schedulable object while its parent is still
running. The information needed to prepare for that child, however, is fixed
earlier than the child itself. MITOSIS treats the parent's execution interval
as an *anticipation window* and establishes model residency inside it.
HORIZON($\gamma$) converts a conformal prediction of the child's model class
into capacity reservations under an explicit ceiling $B=\lfloor\gamma S\rfloor$
on speculatively held capacity, so a wrong prediction has a bounded resource
cost. This repository contains the implementation, the experiment harnesses,
the raw result files, and the analysis scripts that produce every number and
figure in the paper.

## Repository structure

```
src/mitosis/         Implementation: formal model, expansion oracle,
                     HORIZON broker, Kubernetes controller, commit log
analysis/            Shared statistical protocol and provenance manifests
experiments/         One directory per experiment: harness, raw results,
                     manifest, analysis and figure generation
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

| RQ | What it establishes | Cloud? |
|---|---|---|
| RQ1 | Structural entropy and the setup-cost ratio $\rho$ | No (traces included) |
| RQ2 | **Central result:** HORIZON against Belady's MIN | No |
| RQ3 | Speculation cap $\gamma$ and oracle miscoverage | No |
| RQ4 | Expansion Oracle calibration | No |
| RQ5 | Scale-out | No |
| RQ6 | Crash injection and semantic keying | No |
| RQ7 | Live Kubernetes makespan-model fidelity | **Yes** |

The central claim (RQ2) reproduces without any cloud account:

```bash
python experiments/e6_ablations/paired_analysis.py
```

This reads the committed `raw_results.json` and prints the paired analysis:
median ratios with bootstrap intervals, the exact sign test, the
Holm-adjusted values, and the direction counts.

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
  to 0.47% worst-case error. It is not physical geographic separation.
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

## Release used by the submitted paper

Tag `fgcs-submission-v1.0`.

## License

MIT for the code in this repository. Third-party datasets and model weights
retain their own licences and are not redistributed here.
