"""Join the rollout logs of episode shards (standard library only)."""

from __future__ import annotations

import json
from pathlib import Path


def merge_logs(paths: list[Path], target: Path) -> dict:
    """Join the logs of episode shards into one rollout log, in episode order; returns its header.

    All shards must come from the same evaluation: same file and hash, task, seed, checkpoint, episode length and request. Only the
    version of the simulator code may differ, because a part that was evaluated earlier is kept; all versions are then listed in
    ``code_versions``.
    """
    same = ("version", "eval_file", "eval_sha256", "task", "seed", "checkpoint", "episode_length_s")
    header, episodes, versions = None, [], []
    for path in paths:
        records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        first = records[0]
        if header is None:
            header = first
        different = [k for k in same if first.get(k) != header.get(k)]
        requests = [{k: v for k, v in (h.get("request") or {}).items() if k != "code_sha256"} for h in (first, header)]
        if requests[0] != requests[1]:
            different.append("request")
        versions.append((first.get("request") or {}).get("code_sha256"))
        if different:
            raise ValueError(f"{path} is from another evaluation: {', '.join(different)} differ")
        episodes += records[1:]
    if header is None:
        raise ValueError("no logs given")
    numbers = [r["episode"] for r in episodes]
    if len(set(numbers)) != len(numbers):
        raise ValueError(f"episodes appear twice: {sorted({n for n in numbers if numbers.count(n) > 1})}")
    header = {**{k: v for k, v in header.items() if k != "episode_offset"}, "shards": len(paths)}
    if len(set(versions)) > 1:
        header["code_versions"] = sorted({str(v) for v in versions})
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(r) + "\n" for r in [header, *sorted(episodes, key=lambda r: r["episode"])]))
    return header
