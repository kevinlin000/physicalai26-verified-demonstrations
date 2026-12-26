"""Pictures of rollouts at the moments that matter, one row per rollout (general environment).

    python tools/rollout_strip.py "act_desk_v3__laptop:0:laptop, delivered safely" "act_desk_v3__tablet:0:tablet, rule broken:bad" --out outputs/analysis/strip_desk

A row is ``<evaluation>:<episode>:<title>[:bad]``. The moments come from the trace, not from the eye: the start, the first step at which the object is
lifted, the step at which it has gone half of the way, the step at which it is over its target for the first time, and the end. A rollout in which the object was never lifted shows
five moments at equal distances. Under every picture stands its time in the rollout. ``--view`` chooses the front camera, the wrist camera or both.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from failure_analysis import LIFTED, NEAR, RETRY, load_trace, read_evaluation, xyz  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STEPS_PER_SECOND = 60


def moments(trace: dict[str, np.ndarray], carried: str, target: str) -> list[tuple[str, int]]:
    """Five steps of a rollout and what happens there."""
    way, goal = xyz(trace, carried), xyz(trace, target)
    last = len(way) - 1
    lifted = way[:, 2] - way[0, 2] > LIFTED
    if not lifted.any():
        return [("", round(k * last / 4)) for k in range(5)]
    first = int(np.argmax(lifted))
    apart = np.linalg.norm(way[:, :2] - goal[:, :2], axis=1)
    half = int(np.argmax(apart < apart[0] / 2)) if (apart < apart[0] / 2).any() else (first + last) // 2
    over = int(np.argmax(lifted & (apart < NEAR))) if (lifted & (apart < NEAR)).any() else (half + last) // 2
    closed = trace["action_7"] < 0
    closings = np.flatnonzero(closed & ~np.concatenate([[False], closed[:-1]]))
    if len(closings) and first - closings[0] > RETRY:  # it closed its fingers long before the lift: show this attempt instead of the way
        return [("start", 0), ("first attempt", min(int(closings[0]) + 15, first)), ("lifted", first), ("above the target", over), ("end", last)]
    return [("start", 0), ("lifted", first), ("half way", half), ("above the target", over), ("end", last)]


def frames(video: Path, steps: list[int], total: int) -> list[np.ndarray]:
    """The pictures that belong to these steps; the video holds every n-th step."""
    import av

    with av.open(str(video)) as file:
        pictures = [f.to_ndarray(format="rgb24") for f in file.decode(video=0)]
    return [pictures[min(len(pictures) - 1, round(s * len(pictures) / total))] for s in steps]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rows", nargs="+")
    parser.add_argument("--logs", type=Path, default=ROOT / "outputs" / "rollout")
    parser.add_argument("--traces", type=Path, default=ROOT / "outputs" / "traces")
    parser.add_argument("--videos", type=Path, help="folder with the videos, laid out like --traces (default: the same)")
    parser.add_argument("--view", choices=("front", "wrist", "both"), default="front")
    parser.add_argument("--crop", type=float, nargs=4, default=[0, 0, 1, 1], metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"), help="part of each camera picture, 0 to 1")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from plot_style import CRITICAL, GOOD, TEXT_2, plt, save

    made = []
    for row in args.rows:
        name, episode, title, *rest = row.split(":")
        _, folders = read_evaluation(name, args.logs, args.traces)
        folder = folders[int(episode)]
        trace = load_trace(folder)
        carried, target = ("blue_cup", "pink_cup") if "blue_cup_x" in trace else ("mug", "coaster")
        chosen = moments(trace, carried, target)
        video = (args.videos / folder.relative_to(args.traces) if args.videos else folder) / "video.mp4"
        made.append((title, bool(rest), chosen, frames(video, [s for _, s in chosen], len(trace["hand_x"]))))
    left, top, right, bottom = args.crop
    pictures = []
    for _, _, _, shots in made:
        for shot in shots:
            half = shot.shape[1] // 2
            views = {"front": [shot[:, :half]], "wrist": [shot[:, half:]], "both": [shot[:, :half], shot[:, half:]]}[args.view]
            h, w = views[0].shape[:2]
            pictures.append(np.concatenate([v[int(top * h):int(bottom * h), int(left * w):int(right * w)] for v in views], axis=1))
    ratio = pictures[0].shape[0] / pictures[0].shape[1]
    width = 6.9 / 5
    row = width * ratio + 0.34  # a picture, its title and its time
    fig, axes = plt.subplots(len(made), 5, figsize=(6.9, len(made) * row), squeeze=False, gridspec_kw={"wspace": 0.025, "hspace": 0.34 / (width * ratio), "left": 0, "right": 1, "top": 1 - 0.17 / (len(made) * row), "bottom": 0.17 / (len(made) * row)})
    for r, (title, bad, chosen, _) in enumerate(made):
        for c, (what, step) in enumerate(chosen):
            ax = axes[r][c]
            ax.imshow(pictures[5 * r + c], interpolation="lanczos")
            ax.set(xticks=[], yticks=[])
            ax.grid(False)
            for side in ax.spines.values():
                side.set_visible(False)
            ax.set_xlabel(f"{what + ', ' if what else ''}{step / STEPS_PER_SECOND:.1f} s", fontsize=6.8, labelpad=2, color=TEXT_2)
        axes[r][0].set_title(title, fontsize=7.8, color=CRITICAL if bad else GOOD, loc="left", pad=2.5)
    print("figure:", save(fig, args.out))


if __name__ == "__main__":
    main()
