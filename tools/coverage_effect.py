"""Did the policy fail where its dataset has gaps? Success inside and outside the coverage, per object and together (general environment).

    python tools/coverage_effect.py act_cup_v0_nodrop__official act_cup_v1_nodrop__official act_cup_v2_nodrop__official --object blue_cup

``store.py compare`` writes for every start cell of the Object Poses axis how many episodes the dataset has there. This script assigns
the rollouts to these cells and counts successes in filled cells (at least as many episodes as the spec asks for) and in the others. The
evaluations must have the same starts, so it can also say how the other policies did on exactly the rollouts that started in one dataset's gaps:
when they succeed there, the starts themselves were not the problem.

The test between the two groups is Fisher's exact test. It shows a connection between coverage and success, not a cause: cells also differ in their place.

The figure shows the start area of ``--object``, one panel per evaluation: number of episodes per cell, filled cells coloured, every rollout as a mark.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_policies import check_same_episodes, read  # noqa: E402
from stats import fisher_exact  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def cells_of(compared: dict) -> dict[str, list[dict]]:
    """Object -> its start cells with the number of episodes, from the comparison."""
    [axis] = [a for c in compared["comparisons"] if c["spec"] == "object_pose" for a in c["axes"]]
    return {o["object_name"]: [cell for row in o["cells"] for cell in row if cell["inside"]] for o in axis["objects"]}


def cell_at(cells: list[dict], x: float, y: float) -> dict | None:
    return next((c for c in cells if c["x_range"][0] <= x < c["x_range"][1] and c["y_range"][0] <= y < c["y_range"][1]), None)


def split(covered: dict[int, bool], good: dict[int, bool]) -> dict:
    """Runs and successes in both groups, and the test between them."""
    groups = {name: [good[k] for k, c in covered.items() if c == value] for name, value in (("covered", True), ("gap", False))}
    result = {name: {"runs": len(g), "successes": sum(g)} for name, g in groups.items()}
    a, b = result["covered"], result["gap"]
    return result | {"p": fisher_exact(a["successes"], a["runs"], b["successes"], b["runs"]) if a["runs"] and b["runs"] else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("evaluations", nargs="+")
    parser.add_argument("--object", default="blue_cup", help="object of the figure")
    parser.add_argument("--labels", nargs="+", help="titles of the panels")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out = args.out or args.root / "outputs" / "analysis" / "coverage_effect"
    logs = {e: read(args.root / "outputs" / "rollout" / f"{e}.jsonl") for e in args.evaluations}
    for e in args.evaluations[1:]:
        check_same_episodes(logs[args.evaluations[0]], logs[e], (args.evaluations[0], e))
    good = {e: {k: r["status"] == "succeeded" for k, r in log[1].items()} for e, log in logs.items()}
    result: dict[str, dict] = {}
    maps = {}
    for e, (_, runs) in logs.items():
        compared = json.loads((args.root / "outputs" / "compare" / f"{e}.json").read_text())
        [combined] = compared["combined"]
        inside = set(combined["inside_runs"])
        result[e] = {"all axes": split({k: k in inside for k in runs}, good[e])}
        for name, cells in cells_of(compared).items():
            found = {k: cell_at(cells, *r["factors"]["object_position"][name][:2]) for k, r in runs.items()}
            for cell in cells:
                here = [k for k, c in found.items() if c is cell]
                if (len(here), sum(good[e][k] for k in here)) != (cell["runs"], cell["successes"]):
                    raise SystemExit(f"{e}, {name}, cell {cell['i']},{cell['j']}: the comparison counted other runs than the log has")
            covered = {k: bool(c) and c["episodes"] >= c["min_episodes"] for k, c in found.items()}
            others = {o: {"gap_successes": sum(good[o][k] for k, c in covered.items() if not c)} for o in args.evaluations if o != e}
            failing = sorted(({"i": c["i"], "j": c["j"], "episodes": c["episodes"], "runs": c["runs"], "failed": c["runs"] - c["successes"]} for c in cells if c["successes"] < c["runs"]), key=lambda c: -c["failed"])
            result[e][name] = {**split(covered, good[e]), "cells": len(cells), "filled": sum(c["episodes"] >= c["min_episodes"] for c in cells), "same runs": others, "failed_in_gaps": sorted(k for k, c in covered.items() if not c and not good[e][k]), "failing_cells": len(failing), "failing": failing}
        maps[e] = cells_of(compared)[args.object]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))

    from matplotlib.patheffects import withStroke
    from plot_style import BLUE, MUTED, ORANGE, SEQUENTIAL, TEXT_2, plt, save

    fig, axes = plt.subplots(1, len(maps), figsize=(2.25 * len(maps) + 0.3, 2.55), sharex=True, sharey=True, squeeze=False)
    for ax, (e, cells), label in zip(axes[0], maps.items(), args.labels or args.evaluations):
        x0, y0 = min(c["x_range"][0] for c in cells), min(c["y_range"][0] for c in cells)
        for c in cells:
            (left, right), (low, high) = c["x_range"], c["y_range"]
            filled = c["episodes"] >= c["min_episodes"]
            ax.add_patch(plt.Rectangle((100 * (left - x0), 100 * (low - y0)), 100 * (right - left), 100 * (high - low), facecolor=SEQUENTIAL[0] if filled else "white", edgecolor=MUTED, linewidth=0.7, zorder=0))
            ax.text(100 * (left - x0) + 0.25, 100 * (high - y0) - 0.25, str(c["episodes"]), ha="left", va="top", fontsize=6.5, color=TEXT_2, zorder=4, path_effects=[withStroke(linewidth=2.2, foreground=SEQUENTIAL[0] if filled else "white")])
        for value, color, marker, text in ((False, ORANGE, "X", "failed"), (True, BLUE, "o", "succeeded")):
            at = [logs[e][1][k]["factors"]["object_position"][args.object] for k, g in good[e].items() if g == value]
            ax.scatter([100 * (p[0] - x0) for p in at], [100 * (p[1] - y0) for p in at], s=19, c=color, marker=marker, edgecolors="white", linewidths=0.5, label=text, zorder=3)
        ax.set_title(f"{label}: {sum(good[e].values())}/{len(good[e])}")
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_xlabel("sideways (cm)")
        ax.spines[["left", "bottom"]].set_visible(False)
        side = 100 * (max(c["x_range"][1] for c in cells) - x0)
        ax.set(xlim=(-0.3, side + 0.3), ylim=(-0.3, side + 0.3), xticks=range(0, round(side) + 1, 5), yticks=range(0, round(side) + 1, 5))
    axes[0][0].set_ylabel("away from the robot (cm)")
    handles, texts = axes[0][0].get_legend_handles_labels()
    handles += [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor=MUTED, linewidth=0.7) for c in (SEQUENTIAL[0], "white")]
    fig.legend(handles, [f"rollout {t}" for t in texts] + ["cell with enough episodes", "gap (number: episodes)"], loc="lower center", ncols=4, bbox_to_anchor=(0.5, -0.1), handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(w_pad=1.0)
    print("figure:", save(fig, out))


if __name__ == "__main__":
    main()
