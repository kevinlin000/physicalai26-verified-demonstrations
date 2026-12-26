"""Turn a rollout comparison into the configuration of the next recording.

    python tools/next_recording.py --compare outputs/compare/act_cup_v2__validation.json \\
        --base configs/datasets/cup_wide_paced_2.json --name cup_targeted --attempts 100 --seed 1200

``store.py compare`` lists for every cell of the Object Poses and Scene Relation axes how many runs started there and
how many failed. A cell becomes a target of the next recording when

- the dataset has fewer episodes there than the spec asks for and a run started there, or
- at least ``--min_failed`` runs failed there and its failure rate is above the average of all runs.

Its weight is the number of failed runs (at least 1). Use validation runs, not the runs that are reported: their
failures decide which data comes next.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELATION_KINDS = {"PairDistanceRequirement": "distance", "ObstacleOffsetRequirement": "offset"}


def cells(comparison: dict) -> list[dict]:
    """Every cell with runs: its region, runs, failed runs and whether the dataset covers it."""
    found = []
    evaluations = {check["rollout"] for check in comparison["comparisons"]}
    if len(evaluations) != 1:
        raise SystemExit(f"--compare must hold one evaluation, got {sorted(evaluations)}: failure rates of different evaluations do not mix")
    for check in comparison["comparisons"]:
        for axis in check["axes"]:
            for obj in axis.get("objects", []) if axis["axis"] == "object_pose" else []:
                for column in obj["cells"]:
                    for c in column:
                        if c["runs"]:
                            region = {"objects": {obj["object_name"]: {"x": [round(v, 6) for v in c["x_range"]], "y": [round(v, 6) for v in c["y_range"]]}}}
                            found.append({"region": region, "runs": c["runs"], "failed": c["runs"] - c["successes"], "covered": c["episodes"] >= c["min_episodes"],
                                          "label": f"{obj['object_name']} cell ({c['i']}, {c['j']})"})
            for relation in axis.get("relations", []) if axis["axis"] == "scene_relation" else []:
                req = relation["req"]
                width = (req["high"] - req["low"]) / req["bins"]
                for c in relation["cells"].values():
                    if c["runs"]:  # also cells outside the spec's range, when runs started there
                        bounds = [round(req["low"] + (c["k"] + i) * width, 6) for i in (0, 1)]
                        region = {"relation": {"kind": RELATION_KINDS[req["kind"].rsplit("#", 1)[-1]], "objects": req["objects"], "range": bounds}}
                        found.append({"region": region, "runs": c["runs"], "failed": c["runs"] - c["successes"], "covered": c["covered"],
                                      "label": f"{relation['label']} {bounds[0]:g}..{bounds[1]:g} m"})
    return found


def choose(found: list[dict], average: float, min_failed: int) -> list[dict]:
    targets, seen = [], set()
    for c in sorted(found, key=lambda c: -c["failed"]):
        region = json.dumps(c["region"], sort_keys=True)
        if region in seen:  # two specs can ask for the same cell
            continue
        seen.add(region)
        often = c["failed"] >= min_failed and c["failed"] / c["runs"] > average
        if often or not c["covered"]:
            reason = f"{c['label']}: {c['failed']} of {c['runs']} runs failed" + ("" if c["covered"] else ", too few episodes")
            targets.append({"comment": reason, "weight": max(c["failed"], 1), **c["region"]})
    return targets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compare", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True, help="configuration whose task, expert, ranges and light are kept")
    parser.add_argument("--name", required=True)
    parser.add_argument("--attempts", type=int, default=100)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--min_failed", type=int, default=2)
    args = parser.parse_args()
    comparison = json.loads(args.compare.read_text())
    found = cells(comparison)
    runs = comparison["comparisons"][0]["runs"]
    failed = runs - comparison["comparisons"][0]["successes"]
    targets = choose(found, failed / runs, args.min_failed)
    if not targets:
        raise SystemExit("no cell stands out: record more of the same instead")
    config = {**json.loads(args.base.read_text()), "comment": f"Recorded where the runs in {args.compare.name} failed ({failed} of {runs}); written by tools/next_recording.py.",
              "attempts": args.attempts, "seed": args.seed, "targets": targets}
    path = ROOT / "configs" / "datasets" / f"{args.name}.json"
    path.write_text(json.dumps(config, indent=1) + "\n")
    for t in targets:
        print(f"weight {t['weight']:3d}  {t['comment']}")
    print(path)


if __name__ == "__main__":
    main()
