"""Sort the episodes of an evaluation by what went wrong, from the traces.

    python tools/failure_analysis.py act_cup_v0__official act_cup_v2__official --out outputs/analysis/failures

``scripts/rollout_traced.py`` keeps a trace of every episode: positions of the hand and of every tracked object,
finger openings and actions, one row per step (the state in which each action was chosen, so the last row is the state
before the last step). Each failed episode gets the first phase of the task that it did not complete. The classes are
rules of thumb with the thresholds written below, not measurements of a cause; the output lists every episode with its
class and its numbers, so that they can be checked against the videos.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SETTLED = 30
"""After this many steps the objects have dropped onto the table (the cups start 3 cm above it); the hand is still far away."""
LIFTED = 0.03
"""An object counts as lifted when it is this much higher than when it had settled (m)."""
MOVED = 0.03
"""The target object counts as disturbed when it ends this far from where it had settled, seen from above (m)."""
NEAR = 0.06
"""The carried object was brought to the target when it came this close, seen from above, while it was lifted (m)."""
HOLDING = (0.012, 0.033)
"""Mean finger opening while something is held (m). With a cup it is 0.025 and with the mug 0.024; empty fingers close to 0
and open to 0.04."""
RETRY = 60
"""A grasp that begins this many steps after the first one is a new attempt (1 s)."""
PROTECTED = ("laptop", "keyboard", "tablet", "console")
"""Items of the spill-safe task that the mug must not pass over (``electronic`` in the task's ``geometry.py``)."""

NOT_GRASPED, DROPPED, MISSED, DISTURBED, HELD = "never lifted", "lost on the way", "placed beside the target", "moved the target", "still held at the end"
UNSAFE = "goal reached, rule broken"
ORDER = {
    "cup": [NOT_GRASPED, DROPPED, DISTURBED, MISSED, HELD],
    "spill": [UNSAFE, NOT_GRASPED, DROPPED, DISTURBED, MISSED, HELD],
}


def read_evaluation(name: str, logs: Path, traces: Path) -> tuple[list[dict], dict[int, Path]]:
    """The episodes of a joined log and the folder with the trace of each one that finished.

    The folder of an evaluation may still hold shards of an earlier run. A trace is used only when the log of its shard
    answers the same request (with one of the versions of the simulator code that the joined log names) and says exactly the
    same about the episode; two traces of one episode are an error.
    """
    records = [json.loads(line) for line in (logs / f"{name}.jsonl").read_text().splitlines() if line.strip()]
    header, episodes = records[0], {r["episode"]: r for r in records[1:]}
    if len(episodes) != len(records) - 1:
        raise SystemExit(f"{name}: an episode appears twice in the log")
    asked, found = header.get("request"), {}
    accepted = [asked, *({**asked, "code_sha256": version} for version in header.get("code_versions", []))]
    for shard in sorted((traces / name).glob("shard_*/rollout.jsonl")):
        first, *lines = [json.loads(line) for line in shard.read_text().splitlines() if line.strip()] or [{}]
        if first.get("request") not in accepted:
            continue
        for r in lines:
            k = r["episode"]
            if episodes.get(k) != r:
                continue
            if k in found:
                raise SystemExit(f"{name}: episode {k} has two traces, in {found[k].parent.name} and {shard.parent.name}; move the older shard away")
            found[k] = shard.parent / f"episode_{k:03d}"
    finished = [r for r in episodes.values() if r["status"] != "aborted"]
    without = [r["episode"] for r in finished if r["episode"] not in found or not (found[r["episode"]] / "trace.npz").is_file()]
    if without:
        raise SystemExit(f"{name}: no trace of episode(s) {without} belongs to this log")
    return finished, found


def load_trace(folder: Path) -> dict[str, np.ndarray]:
    with np.load(folder / "trace.npz") as file:
        data, columns = file["data"], [str(c) for c in file["columns"]]
    return {name: data[:, i] for i, name in enumerate(columns)}


def xyz(trace: dict, name: str) -> np.ndarray:
    return np.stack([trace[f"{name}_{axis}"] for axis in "xyz"], axis=1)


def classify(trace: dict, carried: str, target: str) -> tuple[str, dict]:
    """Class of a failed episode and the numbers behind it."""
    c, t = xyz(trace, carried), xyz(trace, target)
    settled = min(SETTLED, len(c) - 1)
    height = c[:, 2] - c[settled, 2]
    height[:settled] = 0.0
    apart = np.linalg.norm(c[:, :2] - t[:, :2], axis=1)
    fingers = (trace["finger_1"] + trace["finger_2"]) / 2
    lifted = height > LIFTED
    target_shift = float(np.linalg.norm(t[-1, :2] - t[settled, :2]))
    target_moved = target_shift > MOVED
    closed = trace["action_7"] < 0
    closings = np.flatnonzero(closed & ~np.concatenate([[False], closed[:-1]]))
    held = lifted[-1] and HOLDING[0] < fingers[-1] < HOLDING[1] and math.hypot(c[-1, 0] - trace["hand_x"][-1], c[-1, 1] - trace["hand_y"][-1]) < NEAR
    facts = {
        "max_height": round(float(height.max()), 3), "end_height": round(float(height[-1]), 3), "end_distance": round(float(apart[-1]), 3),
        "target_moved": round(target_shift, 3), "steps": len(c),
        "first_lift_step": int(np.argmax(lifted)) if lifted.any() else None,
        # How often the fingers were told to close, and how far the hand was from the object the first time (0.25 s later, seen from above).
        "closings": len(closings), "first_grasp_offset": None,
        # The object was lifted by a grasp that began at least a second after the first one: the first one had missed.
        "second_grasp": bool(lifted.any() and (before := closings[closings <= np.argmax(lifted)]).size and before[-1] - before[0] >= RETRY),
    }
    if len(closings):
        k = min(int(closings[0]) + 15, len(c) - 1)
        facts["first_grasp_offset"] = round(math.hypot(trace["hand_x"][k] - c[k, 0], trace["hand_y"][k] - c[k, 1]), 3)
    if not lifted.any():
        return (DISTURBED if target_moved else NOT_GRASPED), facts
    if held:
        return HELD, facts
    if not (apart[lifted] < NEAR).any():
        return DROPPED, facts
    return (DISTURBED if target_moved else MISSED), facts


def analyse(name: str, logs: Path, traces: Path) -> dict:
    episodes, folders = read_evaluation(name, logs, traces)
    spill = "mug" in episodes[0]["factors"]["object_position"]
    carried, target = ("mug", "coaster") if spill else ("blue_cup", "pink_cup")
    rows, recovered = [], 0  # recovered: succeeded although the first grasp missed
    for e in episodes:
        row = {"episode": e["episode"], "status": e["status"], "start": e["factors"]["object_position"]}
        transports = {name: t for name, t in e["factors"].get("transport", {}).get("mug", {}).items() if name in PROTECTED}
        if transports:
            nearest = min(transports, key=lambda name: transports[name]["min_clearance"])
            row["transport"] = {"nearest": nearest, **transports[nearest]}
        if e["status"] == "failed":
            if transports and row["transport"]["goal_reached"]:
                row["class"] = UNSAFE
            else:
                row["class"], row["facts"] = classify(load_trace(folders[e["episode"]]), carried, target)
        elif e["status"] == "succeeded":
            recovered += classify(load_trace(folders[e["episode"]]), carried, target)[1]["second_grasp"]
        rows.append(row)
    counts = Counter(r["class"] for r in rows if r["status"] == "failed")
    kind = "spill" if spill else "cup"
    missed = [r["facts"]["first_grasp_offset"] for r in rows if r.get("class") == "never lifted" and r["facts"]["first_grasp_offset"] is not None]
    return {
        "evaluation": name, "kind": kind, "episodes": len(rows), "succeeded": sum(r["status"] == "succeeded" for r in rows), "recovered": recovered,
        "failures": {c: counts[c] for c in ORDER[kind] if counts[c]},
        "missed_by_cm": round(100 * float(np.median(missed)), 1) if missed else None,  # first grasp of the rollouts that never lifted, median
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("evaluations", nargs="+")
    parser.add_argument("--logs", type=Path, default=ROOT / "outputs" / "rollout")
    parser.add_argument("--traces", type=Path, default=ROOT / "outputs" / "traces")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "analysis" / "failures")
    args = parser.parse_args()
    results = [analyse(name, args.logs, args.traces) for name in args.evaluations]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(results, indent=1) + "\n")
    for r in results:
        print(json.dumps({k: v for k, v in r.items() if k != "rows"}))
        for row in r["rows"]:
            if row["status"] == "failed":
                print(f"  episode {row['episode']:3d}: {row['class']}  {json.dumps(row.get('facts') or row.get('transport'))}")


if __name__ == "__main__":
    main()
