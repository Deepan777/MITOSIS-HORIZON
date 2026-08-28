# Reproducibility

Every number, figure and table in the manuscript, mapped to the script that
produces it. Simulation and analysis experiments need no cloud account.

## Conventions

- Commands are run from the repository root with the virtual environment active.
- Every experiment writes a manifest beside its raw results recording the git
  commit, whether the tree was clean, the interpreter version, the platform,
  the full parameter set and the seeds.
- Figure scripts read `raw_results.json` and never re-run the experiment, so a
  figure that has drifted from its data is detectable rather than assumed
  correct.

## RQ map

| RQ | Question | Script | Input | Configuration | Seeds | Output | Figure / table | Cloud? |
|---|---|---|---|---|---|---|---|---|
| RQ1 | Are expansions plastic, and what is $\rho$? | `experiments/e0_plasticity/analyze_m0_runs.py` | `data/traces/m0-*/**/m0_real.db` | depth cap 3 | n/a | `m0_summary.json` | Table 1, Table 2 | No |
| RQ2 | **Does anticipation beat optimal eviction?** | `experiments/e6_ablations/run.py` then `paired_analysis.py` | `raw_results.json` | $\gamma=0.5$, $\delta=0.1$, $R=2$, $K=3$, 3 nodes | 0–9, seeds with $<4$ nodes excluded | `paired_analysis.json` | Table 3, Fig. 3 | No |
| RQ3 | Is the cap load-bearing? | `experiments/e6_ablations/sweep_gamma_delta.py` | `raw_gamma_delta.json` | sweep base $\delta=0.088$ | 0–9 | `raw_gamma_delta.json` | Table 4 | No |
| RQ4 | Is oracle miscoverage calibrated? | `experiments/e8_eo_calibration/run.py`; `grouped_conformal.py` | `data/traces/**/m0_real.db` | targets 0.05/0.1/0.2/0.3 | split seed 0 | `summary.json`, `grouped_conformal.json` | Table 5, Fig. 4 | No |
| RQ5 | Does the advantage persist with substrate size? | `experiments/e7_scale_sim/run.py` | generated | 1–24 nodes | 0–9 | `raw_results.json` | Table 6 | No |
| RQ6 | Are duplicate effects prevented? | `experiments/e3_sxo_crash/run.py`; `analyze_and_plot.py` | generated | 6 crash points, 40 seeds/cell | 0–39 | `summary.json` | Fig. 5, Table 7 | No |
| RQ7 | Does the makespan model match hardware? | `experiments/e11_hw_crosscheck/run.py` | live cluster | 12 sequences, 24 runs | 0–11 | `raw_results.json` | Fig. 6 | **Yes** |
| — | Inter-tier emulation calibration | `experiments/e10_netem_live/run.py` | live node | 25/40/65 ms | n/a | `summary.json` | §6.8 text | **Yes** |
| — | Controller invariants | `experiments/e9_m3_controller/run.py` | live cluster | $\gamma$ cap | n/a | `summary.json` | §6.8 text | **Yes** |

## Reproducing the central result

```bash
python experiments/e6_ablations/paired_analysis.py
```

Expected output, from the committed raw data:

```
regime            rho   n    HOR/Belady [95% CI]  fav   sign_p   holm_p   r_rb  Sig
gpu_7b           9.69   9       2.13 [1.53,3.70]  9/9   0.0039   0.0117   1.00  YES
gpu_1p5b         1.13   9       1.53 [1.12,1.71]  9/9   0.0039   0.0117   1.00  YES
regional_1p5b    0.25   9       1.07 [0.89,1.18]  7/9   0.1797   0.1797   0.47  no
```

The primary test is the **exact two-sided sign test**: schedulers are
deterministic functions of the sampled workflow, so no randomisation-test
justification is available and the sharp null is degenerate. The sign-flip
permutation and Wilcoxon values are printed alongside as
stronger-assumption sensitivity checks and are not used for inference.

## Regenerating figures

```bash
python experiments/e6_ablations/make_timeline_figure.py    # Fig. 2
python experiments/e6_ablations/make_baseline_figure.py    # Fig. 3
python experiments/e8_eo_calibration/analyze_and_plot.py   # Fig. 4
python experiments/e3_sxo_crash/analyze_and_plot.py        # Fig. 5
python experiments/e11_hw_crosscheck/analyze_and_plot.py   # Fig. 6
```

Figure 1 (architecture) is native TikZ in the manuscript source and has no
generating script.

## Dataset preparation

Not redistributed. Obtain independently:

| Dataset | Split | Source |
|---|---|---|
| GSM8K | `test` | `openai/gsm8k` on Hugging Face |
| HotpotQA | distractor `validation` | `hotpotqa/hotpot_qa` on Hugging Face |

## Model preparation

Not redistributed. Four quantised classes, served by `llama.cpp` at release tag
`b10516`. The pin is load-bearing: $\zeta$ is a property of a specific
inference build, so an unpinned engine would change the measured quantity
underneath a running experiment.

| Class | Quantisation |
|---|---|
| SmolLM2-360M | Q8\_0 |
| Qwen2.5-0.5B | Q4\_K\_M |
| Qwen2.5-1.5B | Q4\_K\_M |
| Qwen2.5-7B | Q4\_K\_M |

The harness verifies each artefact against a pinned SHA-256 digest before use
and aborts on mismatch rather than producing traces from unverified weights.

## Cloud experiments

Required only for RQ7 and the two live checks. Set `GCP_PROJECT` and
`GCS_BUCKET`; the scripts carry these as parameters. The published
configuration used Google Kubernetes Engine `1.35.6-gke.1710000` in
`us-central1-a`, with four preemptible node pools (`e2-small`, `e2-medium`,
`e2-standard-4`, `e2-standard-8`) and one NVIDIA T4 session.

These are wall-clock measurements on shared preemptible capacity. They will not
reproduce numerically on another account, and the harness verifies them by
qualitative invariants instead.

## Provenance

`analysis/manifest.py` writes a manifest for every experiment. All committed
manifests record a clean commit, so each result is attributable to a specific
state of the code rather than to a state plus unrecorded edits. Where a
directory hosts more than one analysis, each writes a separately named
manifest so no analysis overwrites another's provenance.

## AI-assisted development

Parts of the implementation in `src/`, the experiment harnesses and the
analysis scripts were written and debugged with assistance from Claude
(Anthropic). The authors reviewed all code and are responsible for it. No
result was produced by an assistant: every reported number is generated by the
scripts in this repository from the committed raw data, and the manifests above
are what makes that checkable.
