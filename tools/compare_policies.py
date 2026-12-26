"""Compare policies that were evaluated on the same episodes, two at a time.

    python tools/compare_policies.py act_cup_v0__official act_cup_v1__official act_cup_v2__official --out outputs/analysis/cup_policies

The starts of an evaluation depend only on its seed and on the number of the episode, so two policies face the same
episodes and their results are paired: episode k of one against episode k of the other. The script checks that instead of
assuming it: same evaluation file and seed, the same episodes, each of them once, and in every pair the same places (within
1 mm), directions, light and instruction. When the simulator's code changed between the two evaluations it says so.

Reported are each policy's rate with its 95 % Wilson interval and, for every pair, the four outcomes and the exact McNemar
test. For the spill-safe task the same is done for reaching the goal at all. ``--common`` compares logs of different length on
the episodes that all of them have, for example an evaluation and the repetition of its first 25 episodes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import goal_reached, mcnemar_exact, paired_table, wilson  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SAME = {"object_position": {"abs_tol": 0.001}, "object_orientation": {"abs_tol": 0.001}, "lighting": {"rel_tol": 1e-5}}
"""The factors of a start and how far two of their numbers may be apart: metres, quaternions, intensity and colour temperature."""


def read(path: Path) -> tuple[dict, dict[int, dict]]:
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    numbers = [r["episode"] for r in records[1:]]
    twice = sorted({n for n in numbers if numbers.count(n) > 1})
    if twice:
        raise SystemExit(f"{path.name}: episodes {twice} appear twice; which one counts?")
    return records[0], {r["episode"]: r for r in records[1:] if r["status"] != "aborted"}


def outcomes(episodes: dict[int, dict]) -> dict[str, dict[int, bool]]:
    """Measure -> episode -> whether it was achieved."""
    result = {"success": {k: r["status"] == "succeeded" for k, r in episodes.items()}}
    goals = {k: goal_reached(r) for k, r in episodes.items()}
    if goals and None not in goals.values():
        result["goal_reached"] = goals
    return result


def start_difference(a: dict, b: dict) -> str | None:
    """The first factor in which the starts of two episodes differ; None when they are the same."""
    for factor, tolerance in SAME.items():
        va, vb = a["factors"].get(factor, {}), b["factors"].get(factor, {})
        if va.keys() != vb.keys() or any(len(va[n]) != len(vb[n]) or not all(math.isclose(u, v, **tolerance) for u, v in zip(va[n], vb[n])) for n in va):
            return factor
    return None if a.get("instruction") == b.get("instruction") else "instruction"


def check_same_episodes(a: tuple[dict, dict], b: tuple[dict, dict], names: tuple[str, str]) -> None:
    (head_a, runs_a), (head_b, runs_b) = a, b
    for key in ("eval_sha256", "seed"):
        if head_a.get(key) != head_b.get(key):
            raise SystemExit(f"{names[0]} and {names[1]} differ in {key}; they did not face the same episodes")
    if runs_a.keys() != runs_b.keys():
        raise SystemExit(f"{names[0]} and {names[1]} have different episodes: {len(runs_a.keys() ^ runs_b.keys())} are in one log only")
    for k in runs_a:
        different = start_difference(runs_a[k], runs_b[k])
        if different:
            raise SystemExit(f"{names[0]} and {names[1]}: episode {k} did not start from the same scene; {different} differs")


def compare(names: list[str], logs: Path, common: bool = False) -> dict:
    data = {name: read(logs / f"{name}.jsonl") for name in names}
    if common:
        shared = set.intersection(*(set(runs) for _, runs in data.values()))
        if not shared:
            raise SystemExit("no episode is in all of these logs")
        data = {name: (head, {k: r for k, r in runs.items() if k in shared}) for name, (head, runs) in data.items()}
    measured = {name: outcomes(episodes) for name, (_, episodes) in data.items()}
    result = {"evaluations": {}, "pairs": [], "notes": []}
    for name, measures in measured.items():
        result["evaluations"][name] = {
            m: {"count": sum(v.values()), "episodes": len(v), "rate": round(sum(v.values()) / len(v), 4), "wilson95": [round(x, 4) for x in wilson(sum(v.values()), len(v))]}
            for m, v in measures.items()
        }
    for a, b in combinations(names, 2):
        check_same_episodes(data[a], data[b], (a, b))
        rules = [(data[name][0].get("request") or {}).get("task_sha256") for name in (a, b)]
        if None not in rules and rules[0] != rules[1]:
            raise SystemExit(f"{a} and {b}: the evaluation file or one that it imports has changed in between, so success may mean two things")
        code = [(data[name][0].get("request") or {}).get("code_sha256") for name in (a, b)]
        if code[0] != code[1]:
            result["notes"].append(f"{a} and {b} were evaluated with different versions of the simulator code")
        for m in measured[a].keys() & measured[b].keys():
            table = paired_table(measured[a][m], measured[b][m])
            result["pairs"].append({"a": a, "b": b, "measure": m, **table, "mcnemar_p": mcnemar_exact(table["only_a"], table["only_b"])})
    result["pairs"].sort(key=lambda p: (p["measure"] != "success", names.index(p["a"]), names.index(p["b"])))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("evaluations", nargs="+")
    parser.add_argument("--logs", type=Path, default=ROOT / "outputs" / "rollout")
    parser.add_argument("--common", action="store_true", help="use only the episodes that all logs have")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = compare(args.evaluations, args.logs, args.common)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.with_suffix(".json").write_text(json.dumps(result, indent=1) + "\n")
    for name, measures in result["evaluations"].items():
        for m, v in measures.items():
            print(f"{name:40s} {m:13s} {v['count']:3d}/{v['episodes']:<3d}  {100 * v['rate']:5.1f} %  [{100 * v['wilson95'][0]:.1f}, {100 * v['wilson95'][1]:.1f}]")
    for p in result["pairs"]:
        print(f"{p['measure']}: {p['a']} vs {p['b']}: both {p['both']}, only first {p['only_a']}, only second {p['only_b']}, neither {p['neither']}, p = {p['mcnemar_p']:.3g}")
    for note in result["notes"]:
        print("note:", note)


if __name__ == "__main__":
    main()
