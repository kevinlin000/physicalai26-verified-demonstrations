"""Shared look of the report figures: one palette, thin marks, hairline grid."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
)
"""Categorical colours in their fixed order (checked for colour-vision deficiency on a white surface)."""
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
GOOD, CRITICAL = "#0aac23", "#dc3c3d"
TEXT, TEXT_2, GRID, MUTED = "#191919", "#666666", "#e4e4e4", "#b9b9b9"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 8.5,
    "text.color": TEXT, "axes.labelcolor": TEXT_2, "axes.edgecolor": MUTED, "axes.linewidth": 0.8, "axes.titlesize": 9,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.7, "grid.linestyle": "-",
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "legend.fontsize": 8,
    "lines.linewidth": 1.8, "lines.solid_capstyle": "round", "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42,
})


def limit_line(ax, value: float, text: str, axis: str = "y") -> None:
    """Dashed reference line that carries its name and number."""
    draw = ax.axhline if axis == "y" else ax.axvline
    draw(value, color=TEXT_2, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1.5)
    if axis == "y":
        ax.annotate(text, (1.0, value), xycoords=("axes fraction", "data"), xytext=(0, 2), textcoords="offset points", ha="right", va="bottom", color=TEXT_2, fontsize=7.5, zorder=5, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.6})
    else:
        ax.annotate(text, (value, 1.0), xycoords=("data", "axes fraction"), xytext=(3, -2), textcoords="offset points", ha="left", va="top", color=TEXT_2, fontsize=7.5)


def save(fig, path: str | Path) -> Path:
    """Write ``path`` and, next to it, the same figure as PDF for the report."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    return path.with_suffix(".png")
