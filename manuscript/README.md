# Manuscript figure and terminology sources

The two schematic figures in the paper are **native TikZ/PGF**, not images.
They are included here so that a reader can regenerate them exactly, and so
that the terminology they use can be checked against the manuscript's
canonical abbreviation map.

## Regenerating Figures 1 and 2

```bash
cd manuscript
pdflatex figures.tex
```

Page 1 is Figure 1 (MITOSIS architecture); page 2 is Figure 2
(anticipation-window timing). No image file, plotting library or data is
involved — both are vector LaTeX.

| File | Figure |
|---|---|
| `figures/mitosis_architecture_final.tex` | Figure 1 — control and data flow across the four planes |
| `figures/anticipation_window_final.tex` | Figure 2 — where model setup falls on the critical path, reactive vs HORIZON |

Figure 2's geometry is exact rather than decorative: the header comment
records the clock it is drawn on, and the saving shown at the foot equals the
overlapped portion of the setup interval by construction.

The remaining figures in the paper are data plots produced by the analysis
pipeline; `REPRODUCIBILITY.md` maps each to the script that regenerates it.

## Terminology

`abbreviations.yml` is the single source of truth for every abbreviation used
in the paper. `tables/abbreviations.tex` (the paper's Table 1) and the acronym
checks in `scripts/validate_fgcs_submission.py` are both verified against it.

The map also records what was deliberately **not** abbreviated. Terms used
only once are spelled out instead, and the `removed:` section names each one
with its reason.

## Validating the manuscript

```bash
python scripts/validate_fgcs_submission.py
```

Checks page count, abstract length, keyword count, placeholder text,
unresolved references, overfull boxes, and acronym discipline — including
that no acronym is used before it is expanded and that the abbreviation table
matches the canonical map. The script exits non-zero on any failure. It needs
the manuscript sources, which are not part of this repository; it is included
so the checks themselves are inspectable.
