"""Which way did the mug take? Spill-safe transfer, from the traces of an evaluation.

    python tools/route_analysis.py act_desk_v2__laptop act_desk_v2__free act_desk_v2__towel --out outputs/analysis/routes

Success alone does not say whether a policy looks at the desk: one that always goes around the middle succeeds with a laptop
and also without one. This script asks for every episode whether the rule forbids the straight way from its start
(``geometry.plan_route`` without a margin) and what the mug did:

    above      the mug was above a device at some moment
    around     a device is in the way; the mug was carried past the whole device, stayed clear of it and did not come back
    straight   nothing forbids the straight way and the mug took it
    detour     nothing forbids the straight way, but the mug went more than 6 cm to the side
    not there  the mug was not carried that far: past the device, or past the middle when no device is in the way

A trace holds the state in which every action was chosen, so what happened during the last step of an episode is only in the
simulator's own record, the ``transport`` factor of the log. When that says that a device was crossed, the class is ``above``.

The figure shows the paths from above, in the frame of the item on the desk.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from failure_analysis import LIFTED, PROTECTED, load_trace, read_evaluation, xyz  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DETOUR = 0.06
"""A path that leaves the straight line by more than this (m) is a detour. The expert's straight ways stay within 2 cm."""
CLASSES = ("around", "above", "straight", "detour", "not there")


def load_geometry():
    """The task's ``geometry.py`` by path: importing the ``simulator`` package would need gymnasium."""
    path = ROOT / "packages/simulator/src/simulator/tasks/spill_safe_transfer/geometry.py"
    spec = importlib.util.spec_from_file_location("_spill_geometry", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def yaw(trace: dict, name: str, row: int = 0) -> float:
    w, x, y, z = (float(trace[f"{name}_q{k}"][row]) for k in "wxyz")
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def judge(trace: dict, geometry, monitor: float | None = None) -> dict:
    """Class of one episode and the numbers behind it. ``monitor`` is the smallest clearance to a device that the simulator measured."""
    import torch

    mug, goal = xyz(trace, "mug"), xyz(trace, "coaster")[0, :2]
    start = mug[0, :2]
    way = goal - start
    length = float(np.linalg.norm(way))

    def outline(name: str, box) -> tuple:
        """Position, yaw and footprint of an object in every row."""
        turned = torch.tensor(np.stack([trace[f"{name}_q{k}"] for k in "wxyz"], axis=1).astype(np.float64))
        return torch.tensor(xyz(trace, name)[:, :2].astype(np.float64)), geometry.yaw_from_quat(turned), geometry.seen_from_above(box, turned)

    items = [(item, tuple(map(float, xyz(trace, name)[0, :2])), yaw(trace, name)) for name, item in geometry.ITEMS.items() if f"{name}_x" in trace]
    wanted, clear, far_side = "direct", {}, 0.5
    for item, place, angle in items:
        if not item.electronic:
            continue
        clear[item.name] = float(geometry.clearance(*outline("mug", geometry.MUG.box), *outline(item.name, item.box)).min())
        _, route = geometry.plan_route(tuple(map(float, start)), tuple(map(float, goal)), yaw(trace, "mug"), item, place, angle, margin=0.0)
        if route != "direct":  # the mug has passed the device when it is beyond the last corner of it, seen along the way
            corners = geometry.footprint_corners(torch.tensor(place, dtype=torch.float64), torch.tensor(angle, dtype=torch.float64), item.footprint).numpy()
            wanted, far_side = route, float(((corners - start) @ way).max() / length**2)
    along = (mug[:, :2] - start) @ way / length**2
    aside = (way[0] * (mug[:, 1] - start[1]) - way[1] * (mug[:, 0] - start[0])) / length
    lifted = mug[:, 2] - mug[0, 2] > LIFTED
    on_way = lifted & (along > 0) & (along < 1)
    side = float(aside[on_way][np.abs(aside[on_way]).argmax()]) if on_way.any() else 0.0
    reached = float(along[lifted].max()) if lifted.any() else 0.0
    nearest = min([*clear.values(), *([] if monitor is None else [monitor])], default=math.inf)
    facts = {
        "wanted": wanted, "furthest_aside": round(side, 4), "far_side": round(far_side, 3), "reached": round(reached, 3), "end": round(float(along[-1]), 3),
        "min_clearance": round(nearest, 4),
    }
    if nearest < 0:
        kind = "above"
    elif min(reached, float(along[-1])) < far_side:
        kind = "not there"
    elif wanted != "direct":
        kind = "around"
    else:
        kind = "detour" if abs(side) > DETOUR else "straight"
    path = mug[lifted][:, :2] if lifted.any() else np.zeros((0, 2))
    if len(path) > 1:
        facts["length_over_straight"] = round(float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()) / length, 3)
    desk = next(((item.name, xy, angle) for item, xy, angle in items if geometry.DESK_X[0] < xy[0] < geometry.DESK_X[1]), None)
    return {"class": kind, **facts, "path": path, "item": desk}


def analyse(name: str, logs: Path, traces: Path, geometry) -> dict:
    episodes, folders = read_evaluation(name, logs, traces)
    rows = []
    for r in episodes:
        measured = [t["min_clearance"] for item, t in r["factors"].get("transport", {}).get("mug", {}).items() if item in PROTECTED]
        rows.append({"episode": r["episode"], "status": r["status"], **judge(load_trace(folders[r["episode"]]), geometry, min(measured, default=None))})
    counts = Counter(r["class"] for r in rows)
    aside, near = [abs(r["furthest_aside"]) for r in rows], [r["min_clearance"] for r in rows if r["wanted"] != "direct"]
    return {
        "evaluation": name, "episodes": len(rows), "classes": {c: counts[c] for c in CLASSES}, "device_in_the_way": sum(r["wanted"] != "direct" for r in rows),
        "succeeded": sum(r["status"] == "succeeded" for r in rows),
        # whatever the class: in how many did the mug leave the straight line, how far, and how close to the device (medians, cm)?
        "went_aside": sum(a > DETOUR for a in aside), "aside_cm": round(100 * median(aside), 1), "clearance_cm": round(100 * median(near), 1) if near else None,
        "rows": rows,
    }


def draw(results: list[dict], geometry, out: Path, labels: list[str], columns: int = 4) -> Path:
    from matplotlib.patches import Rectangle
    from plot_style import AQUA, BLUE, CRITICAL, MUTED, TEXT, YELLOW, plt, save

    colors = {"around": BLUE, "straight": BLUE, "above": CRITICAL, "detour": YELLOW, "not there": MUTED}
    columns = min(columns, len(results))
    rows = -(-len(results) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(1.8 * columns, 1.24 * rows + 0.46), squeeze=False, sharex=True, sharey=True)
    for ax in axes.flat[len(results):]:
        ax.set_visible(False)
    for ax, result, label in zip(axes.flat, results, labels):
        item = None
        for r in result["rows"]:
            path = r["path"]
            if r["item"]:
                item, (x, y), angle = r["item"][0], r["item"][1], r["item"][2]
                c, s = math.cos(angle), math.sin(angle)
                d = path - np.array([x, y])
                path = np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=1)
            else:
                path = path - np.array([0.5, 0.0])
            ax.plot(-path[:, 1], path[:, 0], color=colors[r["class"]], linewidth=0.7, alpha=0.6, zorder=3 if r["class"] in ("around", "straight") else 4)
        if item:
            x0, x1, y0, y1 = geometry.ITEMS[item].footprint
            face = "#d9d9d9" if geometry.ITEMS[item].electronic else "#dff3ec"
            ax.add_patch(Rectangle((-y1, x0), y1 - y0, x1 - x0, facecolor=face, edgecolor=TEXT if geometry.ITEMS[item].electronic else AQUA, linewidth=0.9, zorder=2))
            ax.text(0, (x0 + x1) / 2, item, ha="center", va="center", fontsize=7, color=TEXT, zorder=5)
        ax.set_title(label, fontsize=7.5)
        ax.set_aspect("equal")
        ax.set_xlim(-0.42, 0.42)
        ax.set_ylim(-0.27, 0.27)
        ax.grid(False)
        ax.set_xticks([-0.3, 0.3], ["mug", "coaster"], fontsize=7)
        ax.set_yticks([-0.2, 0, 0.2])
    shown = [name for name in colors if name != "straight" and any(result["classes"][name] or name == "around" and result["classes"]["straight"] for result in results)]
    words = {"around": "allowed way", "above": "above a device", "detour": "needless detour", "not there": "mug did not get there"}
    fig.legend([plt.Line2D([], [], color=colors[name]) for name in shown], [words[name] for name in shown], loc="lower center", ncols=4, bbox_to_anchor=(0.5, -0.02))
    fig.supylabel("away from the robot, m", fontsize=8)
    fig.tight_layout(h_pad=0.6)
    return save(fig, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("evaluations", nargs="+")
    parser.add_argument("--labels", nargs="+", help="titles of the panels")
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--logs", type=Path, default=ROOT / "outputs" / "rollout")
    parser.add_argument("--traces", type=Path, default=ROOT / "outputs" / "traces")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "analysis" / "routes")
    args = parser.parse_args()
    geometry = load_geometry()
    results = [analyse(name, args.logs, args.traces, geometry) for name in args.evaluations]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plain = [{**r, "rows": [{k: v for k, v in row.items() if k not in ("path", "item")} for row in r["rows"]]} for r in results]
    args.out.with_suffix(".json").write_text(json.dumps(plain, indent=1) + "\n")
    for r in results:
        print(json.dumps({k: v for k, v in r.items() if k != "rows"}))
    print("figure:", draw(results, geometry, args.out, args.labels or [name.replace("__", "\n") for name in args.evaluations], args.columns))


if __name__ == "__main__":
    main()
