"""Check the results of ``configs/plans/smoke.json`` before the long Advanced plan starts (standard library only).

    python tools/check_desk_smoke.py [--root <folder with outputs/ and stores/>]

Two attempts of every recording and two episodes of every evaluation are enough to see whether the simulator does what the
task says: the item stands where it should relative to the straight way, the others stay on their shelf, each demonstrator
takes the way it should and is judged as it should be, the simulator's monitor and the verifier measure the same clearance,
and all evaluations start from the same scene. Prints one line per check and ends with exit code 1 when one of them fails.
The images have to be looked at as well.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
from results import code_sha256  # noqa: E402

RECORDINGS = {  # seed -> (item on the desk, keeps the rule, possible routes); the seeds tell the parts of the joined log apart
    9000: ("laptop", True, {"near", "far"}), 9001: ("laptop", False, {"direct"}), 9002: (None, True, {"direct"}),
    9003: ("laptop", True, {"direct"}), 9004: ("towel", True, {"direct"}), 9005: ("keyboard", True, {"near", "far"}),
}
SCENES = {"laptop": "laptop", "free": None, "aside": "laptop", "towel": "towel", "tablet": "tablet"}
"""Evaluation -> item on the desk."""
EPISODES = 2
RECORD = ("min_clearance", "max_tilt", "obstacle_shift")
"""Numbers that every transport record needs, besides ``goal_reached``."""
WAY = {"recording": (0.06, 0.04), "evaluation": (0.045, 0.03)}
"""Largest distance of the item from the straight line and from the middle of the desk (m), as in the task's ``item_start``."""
ASIDE = {"recording": ((0.172, 0.180), 0.12), "evaluation": ((0.173, 0.179), 0.10)}
SLACK = 0.002
"""The object may settle by this much (m)."""


class Report:
    def __init__(self) -> None:
        self.failed = 0

    def __call__(self, ok: bool, text: str) -> None:
        self.failed += not ok
        print(("ok    " if ok else "FAIL  ") + text)


CODE = code_sha256(ROOT)


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def place_problem(places: dict[str, list[float]], item: str | None, aside: bool, kind: str) -> str | None:
    """None when exactly this item is on the desk and stands where the configuration says."""
    on_desk = {name for name, p in places.items() if name not in ("mug", "coaster") and p[0] < 1.0}
    if on_desk != ({item} if item else set()):
        return f"on the desk: {sorted(on_desk)}"
    if item is None:
        return None
    x, y = places[item][:2]
    if aside:
        (low, high), side = ASIDE[kind]
        return None if low - SLACK <= x <= high + SLACK and abs(y) <= side + SLACK else f"{item} at ({x:.3f}, {y:.3f}), not beside the robot"
    (mx, my), (cx, cy) = places["mug"][:2], places["coaster"][:2]
    offset = x - (mx + (y - my) / (cy - my) * (cx - mx))
    most, along = WAY[kind]
    return None if abs(offset) <= most + SLACK and abs(y) <= along + SLACK else f"{item} {offset:+.3f} m beside the straight way at y = {y:.3f}"


def check_recordings(root: Path, report: Report) -> list[dict]:
    attempts, seed = [], None
    for r in records(root / "outputs" / "attempts" / "smoke_desk.jsonl"):
        if r["type"] == "header":
            seed = r["seed"]
            wanted = "straight" if seed == 9001 else "safe"
            same = r.get("demonstrator") == wanted and r.get("code_sha256") == CODE
            if not same:
                report(False, f"seed {seed}: recorded by '{r.get('demonstrator')}' (wanted '{wanted}'), with the present code: {r.get('code_sha256') == CODE}")
        else:
            attempts.append({**r, "seed": seed})
    report(len(attempts) == 2 * len(RECORDINGS), f"{len(attempts)} attempts recorded")
    for seed, (item, keeps_rule, routes) in RECORDINGS.items():
        pair = [a for a in attempts if a["seed"] == seed]
        name = f"seed {seed} ({item or 'nothing'}{' aside' if seed == 9003 else ''})"
        seen = [(a["trajectory"]["delivered"], bool(a["eval_rule"]), a["route"], a["steps"], a["timeouts"]) for a in pair]
        report(
            len(pair) == 2 and all(d and rule == keeps_rule and route in routes and 500 < steps < 1200 and not late for d, rule, route, steps, late in seen),
            f"{name}: delivered, rule kept = {keeps_rule}, routes {[s[2] for s in seen]}, steps {[s[3] for s in seen]}",
        )
        problems = [place_problem(a["start"]["object_position"], item, seed == 9003, "recording") for a in pair]
        report(len(pair) == 2 and not any(problems), f"{name}: placed as configured {[p for p in problems if p] or ''}")
        for a in pair:
            start, end = a["start"]["object_position"], a["end"]
            for other in ("laptop", "keyboard", "towel"):
                if other == item:
                    continue
                moved, height = math.dist(start[other][:2], end[other][:2]), end[other][2]
                if moved > 0.002 or abs(height) > 0.002 or start[other][0] < 2.0:
                    report(False, f"{name}: the {other} does not stay on the shelf (moved {moved:.4f} m, height {height:.4f} m, x {start[other][0]:.2f})")
            pushed = max(v["shift"] for v in a["trajectory"]["items"].values())
            if pushed > 0.003:
                report(False, f"{name}: an item moved by {pushed:.4f} m")
    largest = max((a["trajectory"]["max_tilt"] for a in attempts), default=math.inf)
    report(largest < 15, f"largest tilt {largest:.1f} degrees")
    return attempts


def check_verifier(root: Path, attempts: list[dict], report: Report) -> None:
    checks = json.loads((root / "stores" / "smoke_desk" / "verify.json").read_text())["checks"]
    errors = [f"{c['spec']}: {e}" for c in checks for e in c["errors"]]
    report(not errors and len(checks) == 6, f"six specs checked without errors {errors or ''}")
    axes = {axis["axis"]: axis for c in checks for axis in c["axes"]}
    safety, context = axes["trajectory_safety"], axes["scene_context"]
    unaware = [i for i, a in enumerate(attempts) if a["seed"] == 9001]
    report(safety["unsafe_episodes"] == unaware, f"the verifier rejects episodes {safety['unsafe_episodes']}, the unaware demonstrator recorded {unaware}")
    report(len(safety["margins"]) == 2, f"the verifier measured the way past {[m['passed'] for m in safety['margins']]}")
    for margins in safety["margins"]:
        monitor = [a["trajectory"]["items"][margins["passed"]]["min_clearance"] for a in attempts]  # the verifier lists no episode numbers: sorted
        same = len(monitor) == len(margins["clearances"])
        apart = max((abs(x - y) for x, y in zip(sorted(monitor), sorted(margins["clearances"]))), default=math.inf)
        report(same and apart < 0.002, f"{margins['passed']}: monitor and verifier differ by at most {1000 * apart:.2f} mm in clearance")
    counts = {name: n for t in context["coverage"] for name, n in t["counts"].items()}
    report(
        counts == {"laptop": 4, "keyboard": 2, "tablet": 0, "towel": 2, "nothing": 4} and context["unclear"] == 0,
        f"on the way: {counts}, neither on the way nor clear of it: {context['unclear']}",
    )


def check_evaluations(root: Path, report: Report) -> None:
    starts: dict[str, list[dict]] = {}
    for scene, item in SCENES.items():
        path = root / "outputs" / "rollout" / f"act_smoke__{scene}.jsonl"
        if not path.is_file():
            report(False, f"no evaluation {scene}")
            continue
        header, *episodes = records(path)
        numbers = [e["episode"] for e in episodes]
        finished = numbers == list(range(EPISODES)) and all(e["status"] in ("succeeded", "failed") for e in episodes)
        report(finished and header["request"]["seed"] == 42, f"evaluation {scene}: episodes {numbers}, {[e['status'] for e in episodes]}")
        report(header["request"].get("code_sha256") == CODE, f"evaluation {scene}: made with the present code")
        if not finished:
            continue
        starts[scene] = [e["factors"] for e in episodes]
        problems = []
        for e in episodes:
            places, transport = e["factors"]["object_position"], e["factors"].get("transport", {}).get("mug", {})
            problems.append(place_problem(places, item, scene == "aside", "evaluation"))
            items = set(places) - {"mug", "coaster"}
            empty = [
                name for name, t in transport.items()
                if not isinstance(t.get("goal_reached"), bool) or not all(isinstance(t.get(k), (int, float)) and math.isfinite(t[k]) for k in RECORD)
            ]
            if set(transport) != items or empty:
                problems.append(f"episode {e['episode']}: transport records of {sorted(transport)}, items of the scene {sorted(items)}, incomplete {empty}")
        report(not any(problems), f"evaluation {scene}: the item stands where it should and every item has a record {[p for p in problems if p] or ''}")
    if set(starts) != set(SCENES):
        return

    def same(values: list, tolerance: float) -> bool:
        """Whether these lists of numbers are all there and agree."""
        return all(values) and all(len(v) == len(values[0]) and all(math.isclose(a, b, rel_tol=1e-6, abs_tol=tolerance) for a, b in zip(v, values[0])) for v in values)

    for k in range(EPISODES):
        scene = {name: factors[k] for name, factors in starts.items()}
        for name in ("mug", "coaster"):
            report(same([f["object_position"].get(name) for f in scene.values()], 1e-5), f"episode {k}: the {name} starts at the same place in all evaluations")
        report(same([f["object_orientation"].get("mug") for f in scene.values()], 1e-4), f"episode {k}: the mug is turned the same way in all evaluations")
        report(same([f["lighting"].get("rect_light") for f in scene.values()], 1e-3), f"episode {k}: the light is the same in all evaluations")
        for factor, tolerance in (("object_position", 1e-5), ("object_orientation", 1e-4)):
            values = [scene[name][factor].get(SCENES[name]) for name in ("laptop", "towel", "tablet")]
            report(same(values, tolerance), f"episode {k}: laptop, towel and tablet have the same {factor}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT)
    root, report = parser.parse_args().root, Report()
    attempts = check_recordings(root, report)
    check_verifier(root, attempts, report)
    check_evaluations(root, report)
    print("everything as expected" if not report.failed else f"{report.failed} check(s) failed: do not start the Advanced plan")
    return 1 if report.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
