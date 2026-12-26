"""Draw the way of the mug into pictures of the front camera (general environment).

    python tools/scene_figure.py desk_laptop_c_unaware__000:0:"laptop, straight expert":bad desk_laptop_a__000:0:"laptop, safe expert" \\
        desk_keyboard__000:0:keyboard desk_towel__000:0:towel --out outputs/figures/scene.png

Each picture is the first frame of a recorded episode (``<chunk>:<episode>:<title>[:bad]``); the line shows, on the
desk, the places above which the mug was carried, and the circle the place where it ended. (The mug itself would appear higher up in the
picture, because it was lifted.) ``--still <video>:<title>`` adds the first frame of a
rollout video without a line. The camera is the one of ``spill_safe_transfer_env_cfg.py``.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "packages" / "simulator" / "src" / "simulator" / "tasks" / "spill_safe_transfer" / "spill_safe_transfer_env_cfg.py"
APERTURE = 38.11
"""Horizontal aperture of the front camera (``template/single_arm_franka_cfg.py``), in the unit of its focal length."""


def camera() -> tuple[np.ndarray, np.ndarray, float]:
    """Position, axes (right, up, back) as rows, and focal length in picture widths, from the text of the configuration."""
    source = CONFIG.read_text()
    position, target = (np.array(eval(re.search(rf"^{name} = (\(.*\))$", source, re.MULTILINE).group(1)), float) for name in ("FRONT_CAMERA_POS", "FRONT_CAMERA_TARGET"))
    back = (position - target) / np.linalg.norm(position - target)
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    return position, np.stack([right, np.cross(back, right), back]), float(re.search(r"front\.spawn\.focal_length = ([\d.]+)", source).group(1)) / APERTURE


def project(points: np.ndarray, width: int, height: int) -> np.ndarray:
    """Pixels (x to the right, y down) of points in the robot's frame."""
    position, axes, focal = camera()
    seen = (points - position) @ axes.T
    return np.stack([width / 2 - focal * width * seen[:, 0] / seen[:, 2], height / 2 + focal * width * seen[:, 1] / seen[:, 2]], axis=1)


def frame(video: Path, number: int) -> np.ndarray:
    import av

    with av.open(str(video)) as file:
        for i, picture in enumerate(file.decode(video=0)):
            if i == number:
                return picture.to_ndarray(format="rgb24")
    raise SystemExit(f"{video} has no frame {number}")


def episode(dataset: Path, number: int) -> tuple[np.ndarray, np.ndarray]:
    """First picture of the front camera, and the mug's position in every frame."""
    import pyarrow.parquet as pq

    [table] = [pq.read_table(p, columns=["episode_index", "object_position.mug"]) for p in sorted((dataset / "data").rglob("*.parquet"))]
    rows = np.flatnonzero(np.array(table["episode_index"]) == number)
    if not len(rows):
        raise SystemExit(f"{dataset.name} has no episode {number}")
    [video] = sorted((dataset / "videos" / "observation.images.front").rglob("*.mp4"))
    return frame(video, int(rows[0])), np.stack(table["object_position.mug"].to_numpy())[rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("episodes", nargs="+")
    parser.add_argument("--still", nargs="*", default=[])
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--datasets", type=Path, default=ROOT / "datasets" / "local")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "figures" / "scene.png")
    args = parser.parse_args()
    from plot_style import CRITICAL, plt, save

    panels = []
    for text in args.episodes:
        name, number, title, *kind = text.split(":")
        picture, mug = episode(args.datasets / name, int(number))
        panels.append((picture, title, project(mug * [1, 1, 0], picture.shape[1], picture.shape[0]), CRITICAL if kind == ["bad"] else "white"))
    for text in args.still:
        video, title = text.rsplit(":", 1)
        picture = frame(Path(video), 0)
        if picture.shape[1] > 2 * picture.shape[0]:  # rollout videos show the front view on the left and the wrist view on the right
            picture = picture[:, : picture.shape[1] // 2]
        panels.append((picture, title, None, None))
    rows = -(-len(panels) // args.columns)
    fig, axes = plt.subplots(rows, args.columns, figsize=(6.9, 6.9 / args.columns * 0.86 * rows), squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, (picture, title, way, color) in zip(axes.flat, panels):
        ax.imshow(picture, interpolation="lanczos")
        if way is not None:
            ax.plot(*way.T, color="black", linewidth=2.6, alpha=0.55)
            ax.plot(*way.T, color=color, linewidth=1.5)
            ax.plot(*way[-1], "o", color=color, markeredgecolor="black", markeredgewidth=0.5, markersize=4)
        ax.set(xlim=(0, picture.shape[1]), ylim=(picture.shape[0], 0.0))
        ax.set_title(title, fontsize=8, fontweight="normal", loc="center", pad=2.5)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.95, wspace=0.03, hspace=0.14)
    print("figure:", save(fig, args.out))


if __name__ == "__main__":
    main()
