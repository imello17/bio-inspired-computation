"""Dark-background matplotlib style shared by these figures.

Figures are rendered on a solid dark surface so they stay readable when
embedded on a dark web page. Series colours are the first slots of a
colour-blind-checked categorical palette, always assigned in the same order.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SURFACE = "#191919"
TEXT = "#efefef"
TEXT_MUTED = "#9c9c9c"
GRID = "#383838"

# Categorical slots, fixed order (blue, orange, aqua, yellow, magenta).
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]

# Single-hue sequential ramp (blue), dark -> light. Low values sit near the
# surface colour; high values are the lightest.
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue_seq",
    ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"],
)


def apply():
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT,
            "axes.titlecolor": TEXT,
            "text.color": TEXT,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "xtick.labelcolor": TEXT_MUTED,
            "ytick.labelcolor": TEXT_MUTED,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.grid": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "legend.labelcolor": TEXT,
            "lines.linewidth": 2.0,
            "font.size": 10,
            "axes.titlesize": 11,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )
