"""Shared matplotlib style for MITOSIS paper figures.

Palette validated via the dataviz skill's scripts/validate_palette.js:
blue/orange/aqua pass all-pairs CVD + normal-vision floors at 3 slots
(worst CVD deltaE 9.2, worst normal-vision deltaE 24.0). Aqua sits below
3:1 contrast on a light surface, so anything using SERIES_AQUA carries a
direct label, never color alone -- the "relief rule" from the skill.
Categorical hues are assigned in FIXED order (never cycled): blue is always
MITOSIS/HORIZON (the method), orange is always the strongest baseline,
aqua is a secondary baseline when a third series is needed. The oracle /
theoretical envelope is drawn as a neutral dashed line, never a categorical
color, since it is a reference bound, not a competing series.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

SERIES_MITOSIS = "#2a78d6"   # slot 1 blue
SERIES_BASELINE = "#eb6834"  # slot 2 orange
SERIES_AQUA = "#1baf7a"      # slot 3 aqua -- always pair with a direct label
ORACLE_GRAY = "#52514e"      # neutral reference line (text-secondary), not categorical
GRID_GRAY = "#d8d7d2"
TEXT_PRIMARY = "#0b0b0b"
SURFACE = "#fcfcfb"

STATUS_GOOD = "#0ca30c"
STATUS_CRITICAL = "#d03b3b"


def apply_paper_style() -> None:
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID_GRAY,
        "axes.labelcolor": TEXT_PRIMARY,
        "axes.grid": True,
        "grid.color": GRID_GRAY,
        "grid.linewidth": 0.6,
        "text.color": TEXT_PRIMARY,
        "xtick.color": TEXT_PRIMARY,
        "ytick.color": TEXT_PRIMARY,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 2.0,
        "legend.frameon": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })


def direct_label(ax, x, y, text, color, dx=0.02, **kwargs):
    ax.annotate(text, xy=(x, y), xytext=(x + dx, y), color=color,
                fontsize=9, va="center", ha="left", **kwargs)
