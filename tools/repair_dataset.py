"""Trace the episodes that Trajectory Safety rejects back to their recordings and record those starts again.

    python tools/repair_dataset.py --dataset desk_v0 --expert safe

``store.py verify`` names the episodes of a dataset whose demonstration breaks the rule. A dataset is joined from
recordings, and ``meta/chunks.json`` with the attempt logs says which attempt of which recording every episode came from.
This script counts the rejected episodes per recording and, for each recording that has some, names the configuration of
its replacement: everything that decides where an episode starts stays as it was recorded (task, seed, number of attempts,
ranges, targets), and another demonstrator makes the attempts, of which only those that pass the evaluation rule are kept.

What was recorded is read from the headers of the attempt logs, not from the configuration files, which may have changed
since. When a configuration with the wanted content exists, that one is used; otherwise it is written, never over another one.
It then prints the list of recordings for the next version of the dataset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def episode_sources(dataset: Path, attempts: Path) -> tuple[list[tuple[str, int, int]], dict[str, dict]]:
    """(recording, chunk, attempt) of every episode, in the order in which the chunks were joined, and the configuration of every recording."""
    sources, configs = [], {}
    for chunk in json.loads((dataset / "meta" / "chunks.json").read_text()):
        recording, number = chunk.rsplit("__", 1)
        header, *made = [json.loads(line) for line in (attempts / f"{chunk}.jsonl").read_text().splitlines() if line.strip()]
        config = header.get("config")
        if not config:
            raise SystemExit(f"{chunk}: its attempt log does not hold the configuration, so nobody can say how to record the same starts again")
        if header["seed"] != config["seed"] + int(number):
            raise SystemExit(f"{chunk} was recorded with the seed {header['seed']}, not with {config['seed']} + {int(number)} as its configuration says")
        if configs.setdefault(recording, config) != config:
            raise SystemExit(f"the chunks of {recording} were recorded with different configurations")
        sources += [(recording, int(number), r["attempt"]) for r in made if r.get("type") == "attempt" and r["accepted"]]
    total = json.loads((dataset / "meta" / "info.json").read_text())["total_episodes"]
    if len(sources) != total:
        raise SystemExit(f"{dataset.name} has {total} episodes, but its attempt logs hold {len(sources)} accepted attempts")
    return sources, configs


def unsafe_episodes(verification: dict) -> set[int]:
    axes = [axis for check in verification["checks"] for axis in check["axes"] if axis["axis"] == "trajectory_safety"]
    if not axes:
        raise SystemExit("the verification has no Trajectory Safety result")
    return {e for axis in axes for e in axis["unsafe_episodes"]}


def replacement(recording: str, recorded: dict, expert: str, folder: Path, comment: str) -> str:
    """Name of a configuration that records the same starts with ``expert``; written when there is none."""
    wanted = {**recorded, "expert": expert, "strict": True}
    for path in sorted(folder.glob("*.json")):
        if {k: v for k, v in json.loads(path.read_text()).items() if k != "comment"} == wanted:
            return path.stem
    path = folder / f"{recording}_{expert}.json"
    if path.exists():
        raise SystemExit(f"{path.name} exists and holds another configuration; it is not overwritten")
    path.write_text(json.dumps({"comment": comment, **wanted}, indent=2) + "\n")
    return path.stem


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="name of the joined dataset")
    parser.add_argument("--expert", default="safe", help="demonstrator of the replacement")
    parser.add_argument("--user", default="local")
    parser.add_argument("--root", type=Path, default=ROOT, help="folder with datasets/, stores/ and outputs/")
    parser.add_argument("--configs", type=Path, default=ROOT / "configs" / "datasets")
    args = parser.parse_args()
    sources, recorded = episode_sources(args.root / "datasets" / args.user / args.dataset, args.root / "outputs" / "attempts")
    unsafe = unsafe_episodes(json.loads((args.root / "stores" / args.dataset / "verify.json").read_text()))
    next_version = []
    for name, config in recorded.items():
        episodes = [i for i, (source, *_) in enumerate(sources) if source == name]
        rejected = [i for i in episodes if i in unsafe]
        print(f"{name}: {len(rejected)} of {len(episodes)} episodes break the rule")
        if not rejected:
            next_version.append(name)
            continue
        comment = f"The starts of {name}, recorded again: {len(rejected)} of its {len(episodes)} episodes break the rule. Written by tools/repair_dataset.py."
        other = replacement(name, config, args.expert, args.configs, comment)
        print(f"  replaced by {other}: the same {config['attempts']} starts (task, seed {config['seed']}, ranges), demonstrator '{args.expert}'")
        next_version.append(other)
    print(json.dumps({"from": next_version}))


if __name__ == "__main__":
    main()
