"""
Matplotlib styling using the validated data-viz palette (light mode).

Colors are not decoration — they carry identity, and a bad palette is
unreadable to the ~8% of men with color-vision deficiency. These eight hues
are a CVD-checked categorical set used in FIXED order (never cycled). We also
set recessive gridlines/axes so the data, not the chrome, draws the eye.
"""

from __future__ import annotations

import matplotlib as mpl

# Categorical palette (fixed slot order), from the validated reference palette.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
          "#e87ba4", "#008300", "#6250d6", "#e34948"]

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"       # axes/labels and the "reference" (naive) series
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"

# Stable color per model so every figure paints the same entity the same hue.
MODEL_COLORS = {
    "xgboost": SERIES[0],   # blue
    "mlp": SERIES[1],       # orange
    "linear": SERIES[2],    # aqua
    "naive_seasonal": MUTED,  # gray = the reference floor, not a "real" series
}


def apply_style() -> None:
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": BASELINE,
        "axes.labelcolor": INK_SECONDARY,
        "axes.titlecolor": INK,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "figure.dpi": 120,
    })
