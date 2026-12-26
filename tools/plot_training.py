"""Draw the loss curves of trained policies (general environment).

    python tools/plot_training.py act_cup_v2 act_cup_v2_nodrop [--labels "with dropout" "without dropout"] [--out outputs/figures/training.png]

The left panel shows the reconstruction part of ACT's loss (mean absolute error of the normalized actions), the right one the KL
part, both from ``outputs/policies/<policy>/metrics.csv`` and averaged over ``--window`` steps. It also prints the values at every
third of the training. The curves are training losses: LeRobot holds no episodes back, so they show whether a training has settled,
not how well the policy works.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PARTS = (("l1_loss", "reconstruction (L1)"), ("kld_loss", "KL divergence"))


def read(path: Path) -> dict[str, np.ndarray]:
    with path.open() as file:
        rows = list(csv.DictReader(file))
    return {name: np.array([float(r[name]) for r in rows]) for name in ("step", *(p for p, _ in PARTS))}


def smooth(step: np.ndarray, value: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean over blocks of ``window`` steps, at the end of each block."""
    block = np.ceil(step / window).astype(int)
    ends = np.unique(block)
    return ends * window, np.array([value[block == b].mean() for b in ends])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policies", nargs="+")
    parser.add_argument("--labels", nargs="+", default=None)
    parser.add_argument("--window", type=int, default=1000)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "figures" / "training.png")
    args = parser.parse_args()
    labels = args.labels or args.policies
    if len(labels) != len(args.policies) or len(labels) > 5:
        raise SystemExit("one label per policy, and at most five policies in one figure")
    curves = {label: read(args.root / "outputs" / "policies" / name / "metrics.csv") for label, name in zip(labels, args.policies)}

    from plot_style import AQUA, BLUE, MAGENTA, ORANGE, VIOLET, plt, save

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.3), constrained_layout=True)
    for ax, (part, title) in zip(axes, PARTS):
        for color, (label, curve) in zip((BLUE, ORANGE, AQUA, VIOLET, MAGENTA), curves.items()):
            x, y = smooth(curve["step"], curve[part], args.window)
            ax.plot(x / 1000, y, color=color, lw=1.6, label=label)
        ax.set(title=title, xlabel="training step (thousands)", yscale="log")
        low, high = ax.get_ylim()
        ticks = [m * 10.0**e for e in range(-6, 2) for m in ((1, 2, 5) if high / low < 50 else (1,)) if low <= m * 10.0**e <= high]
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
    if len(curves) > 1:
        axes[0].legend()
    path = save(fig, args.out)
    for label, curve in curves.items():
        last = int(curve["step"][-1])
        x, y = smooth(curve["step"], curve["l1_loss"], args.window)
        print(f"{label}: L1 " + ", ".join(f"{y[np.abs(x - s).argmin()]:.4f} at step {s}" for s in (last // 3, 2 * last // 3, last)))
    print(path)


if __name__ == "__main__":
    main()
