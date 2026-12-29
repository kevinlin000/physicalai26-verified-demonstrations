"""Collect every number of the report from the result files (general environment).

    python tools/report_numbers.py [--root .] [--out outputs/report/numbers.tex]

The report does not contain typed results: it says ``\\N{cup_v2.kept}`` and LaTeX looks the value up in the file that this script
writes. A key that does not exist is printed in red, so a missing or renamed result cannot go unnoticed. ``numbers.json`` next to it
holds the same values for people. Read are

    outputs/attempts/<dataset>.jsonl     attempts and kept recordings
    datasets/<user>/<dataset>/meta/      frames and lengths of the episodes as they are stored
    stores/<dataset>/verify.json         verdict, violations and covered cells per axis
    outputs/policies/<policy>/           training steps, hours, losses
    outputs/rollout/<policy>__<evaluation>.jsonl   success rates with 95 % Wilson intervals
    outputs/compare/<policy>__<evaluation>.json    runs inside the coverage of the training data, and successes among them
    outputs/analysis/*.json              what the other tools have written, every value under its path in the file

and, for every two policies with the same evaluation, the paired comparison (exact McNemar test).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_policies import check_same_episodes, outcomes, read  # noqa: E402
from failure_analysis import PROTECTED  # noqa: E402
from stats import mcnemar_exact, paired_table, wilson  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LAST = 1000
"""The reported loss is the mean over the last so many training steps."""


def percent(value: float) -> str:
    return f"{100 * value:.0f}"


def p_value(p: float) -> str:
    """As it is written after "p": "= 0.031", "< 0.001"."""
    return "< 0.001" if p < 0.001 else f"= {p:.3f}" if p < 0.2 else f"= {p:.2f}"


def of_dataset(attempts: Path) -> dict[str, object]:
    runs = [r for r in map(json.loads, attempts.read_text().splitlines()) if r["type"] == "attempt"]
    kept = [r for r in runs if r["accepted"]]
    numbers = {"attempts": len(runs), "kept": len(kept), "kept_percent": percent(len(kept) / len(runs))}
    rule = [r["eval_rule"] for r in runs if r.get("eval_rule") is not None]
    if rule:
        numbers["rule_kept"] = sum(rule)
    safe = [r["trajectory"]["items"].values() for r in kept if r.get("trajectory")]
    if safe:
        numbers["shift_max_mm"] = f"{1000 * max(item['shift'] for items in safe for item in items):.1f}"
        numbers["tilt_max"] = f"{max(r['trajectory']['max_tilt'] for r in kept):.1f}"
    return numbers


def of_episodes(meta: Path) -> dict[str, object]:
    import pyarrow.parquet as pq

    info = json.loads((meta / "info.json").read_text())
    length = [n for path in sorted((meta / "episodes").rglob("*.parquet")) for n in pq.read_table(path, columns=["length"])["length"].to_pylist()]
    if len(length) != info["total_episodes"] or sum(length) != info["total_frames"]:
        raise SystemExit(f"{meta}: the episode table and info.json disagree")
    seconds = [n / info["fps"] for n in length]
    return {
        "episodes": len(length), "frames": f"{sum(length):,}", "minutes": round(sum(seconds) / 60),
        "seconds_median": f"{statistics.median(seconds):.1f}", "seconds_min": f"{min(seconds):.1f}", "seconds_max": f"{max(seconds):.1f}",
    }


def cells(coverage: dict) -> tuple[int, int, int] | None:
    """(filled, needed, smallest count) of one part of an axis; None for a part that has no cells."""
    need = coverage.get("min_episodes_per_cell") or (coverage.get("req") or {}).get("min_episodes")
    counts = coverage.get("counts")
    if not isinstance(counts, list) or need is None:
        return None
    flat = [n for row in counts for n in (row if isinstance(row, list) else [row])]
    return sum(n >= need for n in flat), len(flat), min(flat)


KNOWN_SCENES = {
    "v0": ("laptop",), "v1": ("laptop",), "v2": ("laptop", "towel", "free", "aside"),
    "v3": ("laptop", "keyboard", "towel", "free", "aside"), "v4": ("laptop", "keyboard", "tablet", "towel", "free", "aside"),
}
"""Evaluations whose scene is in the version of the desk dataset."""
OPEN_SCENES = ("towel", "free", "aside")
"""Evaluations in which the rule allows the straight way."""


def of_store(verify: Path) -> dict[str, object]:
    result = json.loads(verify.read_text())
    numbers: dict[str, object] = {"met": sum(c["passed"] for c in result["checks"]), "specs": len(result["checks"])}
    for check in result["checks"]:
        axis = check["spec"]
        numbers |= {f"{axis}.met": "met" if check["passed"] else "not met", f"{axis}.violations": len(check["violations"]), f"{axis}.warnings": len(check["warnings"])}
        parts = [c for a in check["axes"] for part in a.get("coverage", []) if (c := cells(part))]
        if unsafe := {e for a in check["axes"] for e in a.get("unsafe_episodes", [])}:
            numbers[f"{axis}.unsafe_episodes"] = len(unsafe)
        if parts:
            numbers |= {f"{axis}.filled": sum(p[0] for p in parts), f"{axis}.cells": sum(p[1] for p in parts), f"{axis}.fewest": min(p[2] for p in parts)}
    return numbers


def of_policy(folder: Path) -> dict[str, object]:
    card = json.loads((folder / "policy.json").read_text())
    numbers: dict[str, object] = {"steps": f"{card['steps']:,}", "hours": f"{card['seconds'] / 3600:.1f}", "gpu": card["gpu"].removeprefix("Tesla ").removeprefix("NVIDIA ")}
    with (folder / "metrics.csv").open() as file:
        rows = [{k: float(v) for k, v in row.items() if k in ("step", "l1_loss", "kld_loss")} for row in csv.DictReader(file)]
    for share, name in ((1 / 3, "third"), (2 / 3, "two_thirds"), (1, "last")):
        end = share * card["steps"]
        block = [r["l1_loss"] for r in rows if end - LAST < r["step"] <= end]
        numbers[f"l1_{name}"] = f"{statistics.mean(block):.3f}"
    return numbers


NEAR = 0.50  # m in front of the robot's base


def never_lifted(failures: Path, numbers: dict[str, object]) -> dict[str, object]:
    """The two trainings on desk_v1, from the same starts with tablet, towel and laptop: how often the mug was not picked up, and where it stood then."""
    if not failures.is_file():
        return {}
    rows = {x["evaluation"]: x["rows"] for x in json.loads(failures.read_text())}
    if not all(f"act_desk_v1_s2__{e}" in rows for e in ("tablet", "towel", "laptop")):
        return {}
    more: dict[str, object] = {}
    for policy in ("act_desk_v1", "act_desk_v1_s2"):
        starts = [r for e, n in (("tablet", 50), ("towel", 25), ("laptop", 25)) for r in rows[f"{policy}__{e}"] if r["episode"] < n]
        near = [r for r in starts if r["start"]["mug"][0] < NEAR]
        more |= {f"seeds.{policy}.{name}": sum(r.get("class") == "never lifted" for r in some) for name, some in (("never_lifted", starts), ("never_lifted_near", near))}
        more |= {f"seeds.{policy}.episodes": len(starts), f"seeds.{policy}.near": len(near)}
        # at the towel, of those that moved the mug at all, how many made the needless detour
        carried = numbers.get(f"routes.{policy}__towel.episodes", 0) - numbers.get(f"routes.{policy}__towel.classes.not there", 0)
        more[f"seeds.{policy}.towel_carried"] = carried
    return more


def of_rollout(episodes: dict[int, dict]) -> dict[str, object]:
    numbers: dict[str, object] = {"episodes": len(episodes)}
    for measure, by_episode in outcomes(episodes).items():
        good, name = sum(by_episode.values()), "" if measure == "success" else "goal_"
        low, high = wilson(good, len(by_episode))
        if set(range(25)) <= by_episode.keys():
            numbers[f"{name}first_25"] = sum(by_episode[k] for k in range(25))
        numbers |= {f"{name}successes": good, f"{name}failures": len(by_episode) - good, f"{name}rate": percent(good / len(by_episode)), f"{name}low": percent(low), f"{name}high": percent(high)}
    if deepest := [-t["min_clearance"] for r in episodes.values() for by_item in r["factors"].get("transport", {}).values() for item, t in by_item.items() if item in PROTECTED]:
        numbers["overlap_mm"] = f"{max(0.0, 1000 * max(deepest)):.0f}"  # how far the mug's footprint reached over a device's, at worst
        numbers["grazed"] = sum(0 < d < 0.01 for d in deepest)  # rollouts that broke the rule by less than a centimetre
    return numbers


def of_compare(path: Path) -> dict[str, object]:
    result = json.loads(path.read_text())
    [combined] = result["combined"]
    numbers = {}
    for prefix, part in [("", combined), *((f"{c['spec']}.", c) for c in result["comparisons"])]:
        inside, good = part["runs_in_distribution"], part["successes_in_distribution"]
        numbers |= {f"{prefix}inside": inside, f"{prefix}inside_successes": good, f"{prefix}outside": part["runs"] - inside, f"{prefix}outside_successes": part["successes"] - good}
    return numbers


def flat(value: object, path: str) -> dict[str, object]:
    """Every number and text of a JSON file under its path: {"a": [{"b": 1}]} -> a.0.b. An entry about an evaluation is found by its name."""
    if isinstance(value, (dict, list)):
        parts = value.items() if isinstance(value, dict) else ((p["evaluation"] if isinstance(p, dict) and "evaluation" in p else i, p) for i, p in enumerate(value))
        return {k: v for name, part in parts for k, v in flat(part, f"{path}.{name}").items()}
    return {path: value} if isinstance(value, (int, float, str)) else {}


def collect(root: Path) -> dict[str, object]:
    numbers: dict[str, object] = {}

    def add(prefix: str, values: dict[str, object]) -> None:
        numbers.update({f"{prefix}.{name}": value for name, value in values.items()})

    out = root / "outputs"
    for path in sorted((out / "attempts").glob("*.jsonl")):
        if "__" in path.stem or path.stem.startswith(("smoke_", "look_")):  # parts of a dataset, and tests
            continue
        add(path.stem, of_dataset(path))
        for meta in (root / "datasets").glob(f"*/{path.stem}/meta"):
            add(path.stem, of_episodes(meta))
    parts = [of_dataset(p) for p in sorted((out / "attempts").glob("desk_*__*.jsonl"))]
    if parts:  # the versions of the desk dataset share recordings: every one counted once
        numbers |= {f"desk_recordings.{part}": sum(n[part] for n in parts) for part in ("attempts", "kept")}
    for path in sorted((root / "stores").glob("*/verify.json")):
        add(path.parent.name, of_store(path))
    for path in sorted(p for p in (out / "policies").glob("*/policy.json") if p.parent.name != "act_smoke"):
        add(path.parent.name, of_policy(path.parent))
    logs = {path.stem: read(path) for path in sorted((out / "rollout").glob("*__*.jsonl")) if not path.stem.startswith("act_smoke__")}
    for name, log in logs.items():
        add(name, of_rollout(log[1]))
        compared = out / "compare" / f"{name}.json"
        if compared.is_file():
            add(name, of_compare(compared))
    shifts = [item["obstacle_shift"] for name, log in logs.items() if name.startswith("act_desk_") and "_s2__" not in name for record in log[1].values()
              for item in record["factors"].get("transport", {}).get("mug", {}).values()]
    if shifts:
        numbers["desk.max_shift_mm"] = f"{math.ceil(1e4 * max(shifts)) / 10:.1f}"  # of the first trainings; rounded up: "not more than"
    for (a, log_a), (b, log_b) in combinations(logs.items(), 2):
        rules = [(log[0].get("request") or {}).get("task_sha256") for log in (log_a, log_b)]
        if any(log_a[0].get(k) != log_b[0].get(k) for k in ("eval_file", "eval_sha256", "seed")) or log_a[1].keys() != log_b[1].keys() or (None not in rules and rules[0] != rules[1]):
            continue  # not the same episodes under the same rule
        check_same_episodes(log_a, log_b, (a, b))
        for measure, by_episode in outcomes(log_a[1]).items():
            table = paired_table(by_episode, outcomes(log_b[1])[measure])
            name = "" if measure == "success" else "goal_"
            add(f"{a} vs {b}", {f"{name}only_first": table["only_a"], f"{name}only_second": table["only_b"], f"{name}p": p_value(mcnemar_exact(table["only_a"], table["only_b"]))})
    for path in sorted((out / "analysis").glob("*.json")):
        values = flat(json.loads(path.read_text()), path.stem)
        for key, value in values.items():
            if ".rows." in key:  # single episodes
                continue
            if isinstance(value, float) and (key.endswith(".p") or path.stem.startswith("replay_")):  # a probability, or centimetres
                value = p_value(value) if key.endswith(".p") else f"{value:.2f}"
            numbers[key] = value
    routes = out / "analysis" / "routes.json"
    if routes.is_file():  # starts from which one policy goes around the tablet and straight over the towel
        rows = {r["evaluation"]: {x["episode"]: x for x in r["rows"]} for r in json.loads(routes.read_text())}
        for policy in sorted({name.split("__")[0] for name in rows}):
            tablet, towel = rows.get(f"{policy}__tablet"), rows.get(f"{policy}__towel")
            if tablet and towel:
                numbers[f"{policy}.both.starts"] = len(tablet.keys() & towel.keys())
                both = [k for k in tablet.keys() & towel.keys() if tablet[k]["status"] == "succeeded" and towel[k]["class"] == "straight"]
                numbers[f"{policy}.both.done"] = len(both)
                numbers[f"{policy}.both.delivered"] = sum(towel[k]["status"] == "succeeded" for k in both)
    unseen = [log[1] for name, log in logs.items() if name.endswith(("__console", "__placemat")) and "_s2__" not in name]
    if unseen:  # two objects that no dataset contains, first training
        numbers |= {"unseen.episodes": sum(map(len, unseen)), "unseen.goal_successes": sum(sum(outcomes(e)["goal_reached"].values()) for e in unseen)}
    routes = out / "analysis" / "routes.json"
    way = {x["evaluation"]: {r["episode"]: r["class"] for r in x["rows"]} for x in json.loads(routes.read_text())} if routes.is_file() else {}
    if {"act_desk_v4__console", "act_desk_v4__placemat"} <= way.keys():  # from how many starts did it pass above the one and around the other?
        console, placemat = way["act_desk_v4__console"], way["act_desk_v4__placemat"]
        numbers["unseen.v4_above_and_detour"] = sum(console[k] == "above" and placemat.get(k) == "detour" for k in console)
    twice = [outcomes(logs[f"act_cup_v1_{t}__official"][1])["success"] for t in ("nodrop", "s2") if f"act_cup_v1_{t}__official" in logs]
    effect = out / "analysis" / "coverage_effect.json"
    if len(twice) == 2 and effect.is_file():  # starts that both trainings failed, and how many of them lie in a gap of the blue cup
        gaps = set(json.loads(effect.read_text())["act_cup_v1_nodrop__official"]["blue_cup"]["failed_in_gaps"])
        failed = {k for k in twice[0] if not twice[0][k] and not twice[1][k]}
        numbers |= {"cups.v1_failed_twice": len(failed), "cups.v1_failed_twice_in_gaps": len(failed & gaps)}
    if {"act_desk_v4__tablet", "act_desk_v4__console"} <= logs.keys():  # the same starts with a device of the data and with an unseen one
        tablet, console = (outcomes(logs[f"act_desk_v4__{e}"][1])["success"] for e in ("tablet", "console"))
        table = paired_table({k: tablet[k] for k in console}, console)
        add("unseen.v4_tablet_console", {"only_first": table["only_a"], "only_second": table["only_b"], "p": p_value(mcnemar_exact(table["only_a"], table["only_b"]))})
        numbers["unseen.v4_console_overlap_cm"] = f"{abs(numbers.get('routes.act_desk_v4__console.clearance_cm', 0)):.1f}"
    numbers |= never_lifted(out / "analysis" / "failures.json", numbers)
    return numbers | derived(numbers)


def derived(n: dict[str, object]) -> dict[str, object]:
    """Sums and shares over several files that the text names."""
    more: dict[str, object] = {}
    kept = [n.get(f"cup_v{k}.kept") for k in (0, 1, 2)]
    if None not in kept:
        more |= {"entry.kept": sum(kept), "entry.course_percent": percent((kept[0] + kept[1]) / sum(kept)), "entry.paced_percent": percent(kept[2] / sum(kept))}
    for actions, evaluation in ((100, "validation"), (50, "validation_h50"), (25, "validation_h25")):
        first = n.get(f"act_cup_v2_nodrop__{evaluation}.first_25")
        if first is not None:
            more[f"horizon.h{actions}"] = first
    for expert, dataset in (("course", "cup_v1"), ("paced", "cup_v2")):  # cups that start more than 0.29 m apart
        if f"expert_audit.{dataset}.far.attempts" in n:
            more[f"audit.{expert}_far"] = f"{n[f'expert_audit.{dataset}.far.success']} of {n[f'expert_audit.{dataset}.far.attempts']}"
    for policy in sorted({key.split("__")[0] for key in n if key.startswith("act_desk_v") and "__" in key}):
        known = KNOWN_SCENES.get(policy.removeprefix("act_desk_").split(".")[0], ())
        done = [e for e in known if f"{policy}__{e}.episodes" in n]
        if known and len(done) == len(known):
            more |= {f"{policy}.known.{part}": sum(n[f"{policy}__{e}.{part}"] for e in done) for part in ("successes", "goal_successes", "goal_failures", "episodes")}
            kinds: dict[str, int] = {}
            for e in done:
                prefix = f"failures.{policy}__{e}.failures."
                for key in [key for key in n if key.startswith(prefix)]:
                    kinds[key.removeprefix(prefix)] = kinds.get(key.removeprefix(prefix), 0) + n[key]
            more |= {f"{policy}.known.failures": sum(n[f"{policy}__{e}.failures"] for e in done), **{f"{policy}.known.failures.{kind}": count for kind, count in kinds.items()}}
            more |= {f"{policy}.known.grazed": sum(n[f"{policy}__{e}.grazed"] for e in done), f"{policy}.known.overlap_mm": max(int(n[f"{policy}__{e}.overlap_mm"]) for e in done)}
        ways = [e for e in OPEN_SCENES if f"routes.{policy}__{e}.episodes" in n]
        if len(ways) == len(OPEN_SCENES):
            more |= {f"{policy}.open.{part}": sum(n[f"routes.{policy}__{e}.{key}"] for e in ways) for part, key in (("episodes", "episodes"), ("straight", "classes.straight"), ("detour", "classes.detour"))}
    return more


def tex(value: object) -> str:
    return str(value).replace("%", r"\%").replace("<", r"\ensuremath{<}").replace("_", r"\_")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out = args.out or args.root / "outputs" / "report" / "numbers.tex"
    numbers = collect(args.root)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(numbers, indent=1) + "\n")
    out.write_text("% written by tools/report_numbers.py; do not edit\n" + "".join(f"\\expandafter\\def\\csname n:{key}\\endcsname{{{tex(value)}}}\n" for key, value in numbers.items()))
    print(f"{len(numbers)} numbers -> {out}")


if __name__ == "__main__":
    main()
