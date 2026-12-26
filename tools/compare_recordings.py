"""Were two recordings with the same configuration and seed the same? (general environment)

    python tools/compare_recordings.py first/datasets/local second/datasets/local look_laptop__000 look_towel__000

Compares every stored number (joint positions, actions, object poses, light, ..) of every frame; the videos are not compared. On 24
December the 12 attempts of the smoke test were recorded on two rented machines, and all numbers were identical.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def compare(first: Path, second: Path) -> tuple[int, int, float, str]:
    """Frames, columns, largest difference and the column in which it occurs."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    a, b = (pa.concat_tables([pq.read_table(p) for p in sorted((folder / "data").rglob("*.parquet"))]) for folder in (first, second))
    if a.num_rows != b.num_rows or sorted(a.column_names) != sorted(b.column_names):
        raise SystemExit(f"{first.name}: {a.num_rows} and {b.num_rows} frames, or other columns")
    worst, where = 0.0, ""
    for name in a.column_names:
        x, y = (np.array(table[name].to_pylist(), dtype=float) for table in (a, b))
        difference = np.abs(x - y).max()
        if not np.isnan(worst) and not difference <= worst:  # a value that is not a number counts as the largest difference
            worst, where = float(difference), name
    return a.num_rows, len(a.column_names), worst, where


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    for name in args.names:
        frames, columns, worst, where = compare(args.first / name, args.second / name)
        print(f"{name}: {frames} frames, {columns} columns, " + (f"largest difference {worst:g} in {where}" if where else "identical"))


if __name__ == "__main__":
    main()
