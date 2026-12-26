"""How long do the demonstrations stop above the coaster? Spill-safe transfer, from the recorded episodes (general environment).

    python tools/dwell_analysis.py datasets/local/desk_v3 --out outputs/analysis/dwell_desk_v3.json

A policy sees one image at a time. While the hand stands still, the images look alike, so a policy that predicts again before its prediction
has reached the end of the stop starts the stop again. The script counts for every episode the steps in which the mug is within ``NEAR`` of
the coaster, seen from above, and still at least ``HIGH`` above its place on the desk. Several folders are counted together.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

NEAR, HIGH = 0.03, 0.12


def steps_above(mug: np.ndarray, coaster: np.ndarray) -> int:
    """Steps of one episode in which the raised mug is over the coaster; both arrays are (steps, 3)."""
    over = np.linalg.norm(mug[:, :2] - coaster[:, :2], axis=1) < NEAR
    return int((over & (mug[:, 2] - mug[0, 2] > HIGH)).sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    counts = []
    for folder in args.datasets:
        frame = pd.concat([pd.read_parquet(p, columns=["episode_index", "object_position.mug", "object_position.coaster"]) for p in sorted((folder / "data").rglob("*.parquet"))])
        counts += [steps_above(np.stack(e["object_position.mug"]), np.stack(e["object_position.coaster"])) for _, e in frame.groupby("episode_index")]
    low, middle, high = np.percentile(counts, [5, 50, 95])
    result = {"episodes": len(counts), "median": round(middle), "p5": round(low), "p95": round(high), "near_cm": round(100 * NEAR), "high_cm": round(100 * HIGH)}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
