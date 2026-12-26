"""Compare two scripted experts on the same starts, from their attempt logs.

    python tools/expert_audit.py --a cup_v1 --b cup_v2 --out outputs/analysis/expert_audit

A dataset holds only successful episodes, so it cannot show where the expert fails. The attempt logs can:
every attempt is in them with its start and with the verdict of the evaluation rule. Both datasets were recorded
with the same seeds, so attempt k of chunk c starts from the same scene in both and the comparison is paired. The
script checks that: the seeds of a chunk must be equal and no object may start more than 1 mm apart.

The figure shows every start in the two distances that the hand has to cover: from its rest pose to the blue cup, and
from there to the pink cup. An expert with a fixed timetable fails where one of them is too long.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import mcnemar_exact, paired_table, wilson  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EDGES = [0.11, 0.17, 0.23, 0.29, 0.35, 0.41]
"""Cells of the cup distance (m), those of my_specs/cup_stacking/scene_relation.ttl."""
REST_HAND_XY = (9.0, 6.307)
"""The hand's rest pose, seen from above (m): 30.7 cm in front of the robot's base."""
UNTOUCHED = 0.03
"""A blue cup that ends this close to its start was never picked up (m)."""


SAME_START = 0.001
"""Two attempts are a pair when every object starts this close to its place in the other one (m)."""


def attempts(folder: Path, name: str) -> dict[tuple[int, int], dict]:
    """(chunk, attempt) -> record, with the seed of the chunk and the distance between the cups at the start."""
    result = {}
    joined = folder / f"{name}.jsonl"  # the log of a joined dataset holds one header per chunk, in the order in which they were joined
    for path in [joined] if joined.is_file() else sorted(folder.glob(f"{name}__*.jsonl")):
        chunk, seed = -1 if path == joined else int(path.stem.rsplit("__", 1)[1]), None
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get("type") == "header":
                seed = r["seed"]
                chunk += path == joined
            if r.get("type") == "attempt":
                if (chunk, r["attempt"]) in result:
                    raise SystemExit(f"{path}: attempt {r['attempt']} appears twice")
                blue, pink = (r["start"]["object_position"][k] for k in ("blue_cup", "pink_cup"))
                result[(chunk, r["attempt"])] = {
                    **r, "seed": seed, "distance": math.dist(blue[:2], pink[:2]), "reach": math.dist(REST_HAND_XY, blue[:2]), "xy": (*blue[:2], *pink[:2]),
                    "untouched": math.dist(blue[:2], r["end"]["blue_cup"][:2]) < UNTOUCHED,
                }
    if not result:
        raise SystemExit(f"no attempts in {folder}/{name}.jsonl or {name}__*.jsonl")
    return result


def beyond(rows: dict, distance: float) -> dict:
    """All attempts whose cups start further apart, also those beyond the last cell."""
    far = [r["eval_rule"] for r in rows.values() if r["distance"] > distance]
    return {"distance": distance, "success": sum(far), "attempts": len(far)}


def by_distance(rows: dict) -> list[dict]:
    table = []
    for low, high in zip(EDGES, EDGES[1:]):
        inside = [r["eval_rule"] for r in rows.values() if low <= r["distance"] < high or r["distance"] == high == EDGES[-1]]
        interval = wilson(sum(inside), len(inside))
        table.append({"from": low, "to": high, "success": sum(inside), "attempts": len(inside), "wilson95": [round(v, 4) for v in interval]})
    return table


def pair(a: dict, b: dict) -> tuple[list, float]:
    """The attempts that both experts made from the same start, and the largest difference between two starts of a pair (m)."""
    if a.keys() != b.keys():
        raise SystemExit(f"{len(a.keys() ^ b.keys())} attempts were made by one expert only; compare complete chunks")
    keys = sorted(a)
    moved = max(max(abs(u - v) for u, v in zip(a[k]["xy"], b[k]["xy"])) for k in keys)
    if any(a[k]["seed"] != b[k]["seed"] for k in keys) or moved > SAME_START:
        raise SystemExit(f"these are not the same starts: objects differ by up to {moved:.4f} m, or the seeds differ")
    return keys, moved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", default="cup_v1", help="a joined dataset, or a recording with its chunks")
    parser.add_argument("--b", default="cup_v2")
    parser.add_argument("--labels", nargs=2, default=["course expert (fixed timetable)", "paced expert (ours)"])
    parser.add_argument("--attempts", type=Path, default=ROOT / "outputs" / "attempts")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "analysis" / "expert_audit")
    args = parser.parse_args()
    data = {name: attempts(args.attempts, name) for name in (args.a, args.b)}
    a, b = data[args.a], data[args.b]
    common, moved = pair(a, b)
    pairs = paired_table({k: a[k]["eval_rule"] for k in common}, {k: b[k]["eval_rule"] for k in common})
    result = {
        "a": args.a, "b": args.b, "paired_attempts": len(common), "largest_start_difference_m": round(moved, 6), "pairs": pairs,
        "mcnemar_p": mcnemar_exact(pairs["only_a"], pairs["only_b"]),
    }
    for name, rows in data.items():
        ok = sum(r["eval_rule"] for r in rows.values())
        steps = [r["steps"] for r in rows.values()]
        failed = [r for r in rows.values() if not r["eval_rule"]]
        result[name] = {
            "attempts": len(rows), "success": ok, "wilson95": [round(v, 4) for v in wilson(ok, len(rows))], "accepted": sum(r["accepted"] for r in rows.values()),
            "failed_without_picking_up": sum(r["untouched"] for r in failed), "failed_after_picking_up": sum(not r["untouched"] for r in failed),
            "steps_median": median(steps), "steps_max": max(steps), "by_distance": by_distance(rows), "far": beyond(rows, 0.29),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))

    from plot_style import BLUE, ORANGE, limit_line, plt, save

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), sharex=True, sharey=True)
    for ax, name, label in zip(axes, (args.a, args.b), args.labels):
        for good, color, marker, text in ((False, ORANGE, "X", "failed"), (True, BLUE, "o", "stacked")):
            chosen = [r for r in data[name].values() if bool(r["eval_rule"]) == good]
            ax.scatter([r["reach"] for r in chosen], [r["distance"] for r in chosen], s=26, c=color, marker=marker, edgecolors="white", linewidths=0.6, label=f"{text} ({len(chosen)})", zorder=3)
        ax.set_title(f"{label}: {result[name]['success']}/{result[name]['attempts']}")
        ax.set_xlabel("hand's rest pose to the blue cup, from above (m)")
        ax.grid(axis="x")
        limit_line(ax, 0.288, "120 steps: 0.29 m")
    axes[0].set_ylabel("blue cup to pink cup (m)")
    axes[0].set_ylim(0.09, 0.50)
    handles, texts = axes[1].get_legend_handles_labels()
    for ax in axes:
        ax.legend(loc="upper left", ncols=2, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.1)
    fig.tight_layout(w_pad=1.5)
    print("figure:", save(fig, args.out))


if __name__ == "__main__":
    main()
