"""Is an evaluation the same when it is repeated on another machine? (general environment)

    python tools/compare_reruns.py outputs/first/act_desk_v2__free.jsonl outputs/rollout/act_desk_v2__free.jsonl [more pairs] --out outputs/analysis/reruns.json

Compares pairs of rollout logs with the same request (the first may hold only some of the rollouts): are the starts the same, is the outcome of every rollout the same, and how far apart are the smallest
clearances and the largest tilts of the same rollout? The policy's input are rendered images, so its motion can differ although the start does not.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_policies import read  # noqa: E402

START = ("object_position", "object_orientation", "object_color", "object_reference", "lighting", "bounding_box")


def compare(first: Path, second: Path) -> dict:
    (_, a), (_, b) = read(first), read(second)
    if not a.keys() <= b.keys():
        raise SystemExit(f"{first} has rollouts that {second} does not have")
    starts = sum(all(a[k]["factors"].get(f) == b[k]["factors"].get(f) for f in START) for k in a)
    apart = {"min_clearance": 0.0, "max_tilt": 0.0}
    for k in a:
        for carried, items in a[k]["factors"].get("transport", {}).items():
            for item, values in items.items():
                for key in apart:
                    apart[key] = max(apart[key], abs(values[key] - b[k]["factors"]["transport"][carried][item][key]))
    return {"evaluation": second.stem, "episodes": len(a), "same_starts": starts, "same_outcomes": sum(a[k]["status"] == b[k]["status"] for k in a),
            "clearance_mm": round(1000 * apart["min_clearance"]), "tilt_deg": round(apart["max_tilt"], 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if len(args.logs) % 2:
        parser.error("logs come in pairs")
    pairs = [compare(a, b) for a, b in zip(args.logs[::2], args.logs[1::2])]
    total = {k: (max if k in ("clearance_mm", "tilt_deg") else sum)(p[k] for p in pairs) for k in pairs[0] if k != "evaluation"}
    result = {"total": total, "pairs": pairs}
    if args.out:
        args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
