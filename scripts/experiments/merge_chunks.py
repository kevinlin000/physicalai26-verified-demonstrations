"""Join the chunks of a dataset into one LeRobot dataset (run in the general environment, ``.venv``).

    python scripts/experiments/merge_chunks.py <name> [--from <name> [<name> ...]]

Joins ``datasets/<user>/<name>__*`` in chunk order into ``datasets/<user>/<name>``. With
``--from`` it joins the chunks of several recorded datasets instead, for example a first
dataset and the episodes recorded later for its gaps. The attempt logs are joined the same
way into ``outputs/attempts/<name>.jsonl``, and ``meta/chunks.json`` lists what went in.

A recording has columns for the items of its scene only. When one recording shows an item that the others did not have (the
tablet), the others get its columns before they are joined: the item is written at its place on the shelf, off the desk, where
every scene keeps the items that it does not show. ``meta/added_columns.json`` lists the chunks and columns this was done for.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GEOMETRY = ROOT / "packages" / "simulator" / "src" / "simulator" / "tasks" / "spill_safe_transfer" / "geometry.py"


def shelf_columns(name: str) -> dict[str, list[float]]:
    """The columns of an item of the spill-safe task that lies on the shelf."""
    spec = importlib.util.spec_from_file_location("desk_geometry", GEOMETRY)
    geometry = sys.modules.setdefault("desk_geometry", importlib.util.module_from_spec(spec))
    if not hasattr(geometry, "ITEMS"):
        spec.loader.exec_module(geometry)
    item = geometry.ITEMS[name]
    return {
        f"object_position.{name}": [*item.parked, 0.0], f"object_orientation.{name}": [1.0, 0.0, 0.0, 0.0],
        f"bounding_box.{name}": [float(v) for v in item.box],
    }


def add_columns(chunk: Path, features: dict, target: Path) -> list[str]:
    """Copy ``chunk`` to ``target`` (videos as a link) with every column of ``features``, in that order. Returns the added columns."""
    import numpy as np
    import pandas as pd
    from lerobot.datasets.compute_stats import get_feature_stats
    from lerobot.datasets.utils import load_info, write_info

    info = json.loads((chunk / "meta" / "info.json").read_text())
    added = [c for c in features if c not in info["features"]]
    values: dict[str, list[float]] = {}
    for name in dict.fromkeys(c.split(".", 1)[1] for c in added if "." in c):
        values.update(shelf_columns(name))
    if unknown := [c for c in added if c not in values]:
        raise SystemExit(f"{chunk.name} has no column {unknown}, and only items of the spill-safe task can be added")
    shutil.copytree(chunk / "meta", target / "meta")
    shutil.copytree(chunk / "data", target / "data")
    (target / "videos").symlink_to((chunk / "videos").resolve())

    def constant(column: str, rows: int) -> np.ndarray:
        return np.tile(np.asarray(values[column], dtype=np.float32), (rows, 1))

    order = [c for c, f in features.items() if f["dtype"] != "video"]
    for path in sorted((target / "data").rglob("*.parquet")):
        frame = pd.read_parquet(path)
        for column in added:
            frame[column] = list(constant(column, len(frame)))
        frame[order].to_parquet(path, index=False)
    for path in sorted((target / "meta" / "episodes").rglob("*.parquet")):
        frame = pd.read_parquet(path)
        for column in added:
            stats = [get_feature_stats(constant(column, n), axis=0, keepdims=False) for n in frame["length"]]
            for key in stats[0]:
                frame[f"stats/{column}/{key}"] = [np.atleast_1d(s[key]) for s in stats]
        frame.to_parquet(path, index=False)
    total = json.loads((target / "meta" / "stats.json").read_text())
    for column in added:
        stats = get_feature_stats(constant(column, info["total_frames"]), axis=0, keepdims=False)
        total[column] = {key: np.atleast_1d(value).tolist() for key, value in stats.items()}
    (target / "meta" / "stats.json").write_text(json.dumps(total, indent=4))
    info = load_info(target)
    info["features"] = {c: info["features"].get(c, features[c]) for c in features}
    write_info(info, target)
    return added


def same_columns(chunks: list[Path], work: Path) -> tuple[list[Path], dict[str, list[str]]]:
    """The chunks with the columns of the one that has most of them; those that lack some are copied to ``work`` first."""
    features = [json.loads((p / "meta" / "info.json").read_text())["features"] for p in chunks]
    fullest = max(features, key=len)
    if odd := sorted({c for f in features for c in f} - set(fullest)):
        raise SystemExit(f"no chunk has all columns: {odd} are missing in the one with most of them")
    roots, added = [], {}
    for chunk, own in zip(chunks, features):
        if set(own) == set(fullest):
            roots.append(chunk)
        else:
            roots.append(work / chunk.name)
            added[chunk.name] = add_columns(chunk, fullest, roots[-1])
    return roots, added


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name")
    parser.add_argument("--from", dest="sources", nargs="+", default=None)
    parser.add_argument("--user", default=os.environ.get("HF_USER", "local"))
    parser.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    args = parser.parse_args()

    from lerobot.datasets.aggregate import aggregate_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    base = args.datasets / args.user
    chunks = []
    for source in args.sources or [args.name]:
        found = sorted(p for p in base.glob(f"{source}__*") if (p / "meta" / "info.json").is_file())
        if not found:
            raise SystemExit(f"no chunks {base}/{source}__*")
        chunks += found
    with_episodes = [p for p in chunks if json.loads((p / "meta" / "info.json").read_text())["total_episodes"] > 0]
    target = base / args.name
    if target.exists():
        shutil.rmtree(target)
    with tempfile.TemporaryDirectory(dir=base, prefix=".columns_") as work:
        roots, added = same_columns(with_episodes, Path(work))
        aggregate_datasets(
            repo_ids=[f"{args.user}/{p.name}" for p in with_episodes],
            aggr_repo_id=f"{args.user}/{args.name}",
            roots=roots,
            aggr_root=target,
        )
    meta = LeRobotDatasetMetadata(f"{args.user}/{args.name}", root=target)
    expected = sum(json.loads((p / "meta" / "info.json").read_text())["total_episodes"] for p in with_episodes)
    if meta.total_episodes != expected:
        raise SystemExit(f"{args.name} has {meta.total_episodes} episodes, the chunks have {expected}")
    (target / "meta" / "chunks.json").write_text(json.dumps([p.name for p in with_episodes], indent=1) + "\n")
    if added:
        (target / "meta" / "added_columns.json").write_text(json.dumps(added, indent=1) + "\n")

    logs = [ROOT / "outputs" / "attempts" / f"{p.name}.jsonl" for p in chunks]
    if all(log.is_file() for log in logs):
        joined = ROOT / "outputs" / "attempts" / f"{args.name}.jsonl"
        joined.write_text("".join(log.read_text() for log in logs))
    print(json.dumps({"dataset": args.name, "chunks": len(with_episodes), "episodes": meta.total_episodes, "frames": meta.total_frames}))


if __name__ == "__main__":
    main()
