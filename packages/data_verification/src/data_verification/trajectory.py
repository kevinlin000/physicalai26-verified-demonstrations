"""Facts about whole episodes, computed from the per-frame columns of a LeRobot v3 dataset (project extension).

The provided axes read the first frame of each episode. A rule about the way ("never
carry the mug over the laptop") needs every frame. This module recomputes the relevant
quantities from the recorded positions, orientations and bounding boxes. It does not import
the simulator and does not trust its monitor, so the two can be checked against each other.

Columns (written by ``simulator.utils.trajectory_columns``; keep the prefixes in sync):

    object_position.<name>     [x, y, z]                                    every tracked object
    object_orientation.<name>  [qw, qx, qy, qz]                             objects whose tilt or yaw matters
    bounding_box.<name>        [x_min, x_max, y_min, y_max, z_min, z_max]   in the object's own frame

A footprint is what the bounding box covers seen from above: the smallest rectangle in the direction
of the object's yaw that holds the projections of its eight corners. A mug's includes its handle, and
it grows when the mug is tilted, because the rim then leans out over the base. An object counts as
carried when it moved more than ``MOVED`` during the episode, up or sideways.

A fact is only as good as the frames it was computed from. An episode with a missing or repeated
frame, a value that is not finite or a quaternion that is not a rotation is refused (``DatasetError``):
what happened in a missing frame cannot be called safe.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .dataset import OBJECT_POSITION_KEY_PREFIX, DatasetError

OBJECT_ORIENTATION_KEY_PREFIX = "object_orientation."
BOUNDING_BOX_KEY_PREFIX = "bounding_box."
MOVED = 0.05
"""An object that moved further than this (m) was carried."""


@dataclass(frozen=True)
class Transport:
    """One object carried past another in one episode."""

    carried: str
    passed: str
    min_clearance: float
    """Smallest distance between the two footprints over all frames (m); negative when one was above the other."""
    max_tilt: float
    """Largest angle between the carried object's axis and the vertical (degrees)."""
    obstacle_shift: float
    """How far a corner of the other object's footprint moved from its place (m): pushed or turned."""


# ---- Geometry (world frame, (T, 4, 2) corners in counter-clockwise order) ----------------


def rotate(quaternions: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """(T, P, 3) vectors (P, 3) turned by unit quaternions (T, 4): v + 2 w (q x v) + 2 q x (q x v)."""
    w, q = quaternions[:, None, :1], np.broadcast_to(quaternions[:, None, 1:], (len(quaternions), len(vectors), 3))
    once = np.cross(q, vectors[None])
    return vectors[None] + 2.0 * w * once + 2.0 * np.cross(q, once)


def footprint_corners(centre: np.ndarray, quaternions: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Corners (T, 4, 2) of the footprint of a box at ``centre`` (T, 2) with the given orientations."""
    solid = np.array([(x, y, z) for x in box[0:2] for y in box[2:4] for z in box[4:6]], dtype=float)
    seen = rotate(quaternions, solid)[..., :2]  # the eight corners from above, relative to the centre
    yaw = yaw_radians(quaternions)
    ahead = np.stack([np.cos(yaw), np.sin(yaw)], axis=-1)
    left = np.stack([-ahead[:, 1], ahead[:, 0]], axis=-1)
    x, y = (seen * ahead[:, None]).sum(-1), (seen * left[:, None]).sum(-1)
    sides = [(x.min(1), y.min(1)), (x.max(1), y.min(1)), (x.max(1), y.max(1)), (x.min(1), y.max(1))]
    return centre[:, None] + np.stack([a[:, None] * ahead + b[:, None] * left for a, b in sides], axis=1)


def _to_edges(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """(T,) smallest distance from any of ``points`` (T, P, 2) to any edge of ``polygon`` (T, 4, 2)."""
    start, edge = polygon, np.roll(polygon, -1, axis=1) - polygon
    from_start = points[:, :, None, :] - start[:, None, :, :]
    length2 = np.maximum((edge**2).sum(-1), 1e-18)[:, None, :]
    along = np.clip((from_start * edge[:, None]).sum(-1) / length2, 0.0, 1.0)
    return np.linalg.norm(from_start - along[..., None] * edge[:, None], axis=-1).min(axis=(1, 2))


def _beyond_edges(polygon: np.ndarray, other: np.ndarray) -> np.ndarray:
    """(T,) the best separation of ``other`` from ``polygon`` along the polygon's outward normals; negative when none separates them."""
    edge = np.roll(polygon, -1, axis=1) - polygon
    normal = np.stack([edge[..., 1], -edge[..., 0]], axis=-1) / np.linalg.norm(edge, axis=-1, keepdims=True)
    outward = ((other[:, None, :, :] - polygon[:, :, None, :]) * normal[:, :, None, :]).sum(-1)  # (T, edges, corners)
    return outward.min(axis=2).max(axis=1)


def clearance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(T,) distance between two footprints given by their corners; minus the depth of the overlap when they overlap."""
    separation = np.maximum(_beyond_edges(a, b), _beyond_edges(b, a))
    return np.where(separation > 0, np.minimum(_to_edges(a, b), _to_edges(b, a)), separation)


def tilt_degrees(quaternions: np.ndarray) -> np.ndarray:
    """Angle between the object's z axis and the vertical for (T, 4) unit quaternions (w, x, y, z)."""
    _, x, y, _ = quaternions.T
    return np.degrees(np.arccos(np.clip(1.0 - 2.0 * (x**2 + y**2), -1.0, 1.0)))


def yaw_radians(quaternions: np.ndarray) -> np.ndarray:
    w, x, y, z = quaternions.T
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y**2 + z**2))


# ---- Dataset --------------------------------------------------------------------------------


def read_columns(root: str | Path, prefixes: tuple[str, ...]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The columns with one of ``prefixes`` as (frames, width) arrays in episode and frame order, and each frame's episode."""
    root = Path(root)
    features = json.loads((root / "meta" / "info.json").read_text()).get("features", {})
    keys = sorted(k for k in features if k.startswith(prefixes))
    shards = sorted((root / "data").glob("**/*.parquet"))
    if not shards:
        raise DatasetError(f"No parquet shards under {root / 'data'}")
    table = pa.concat_tables([pq.read_table(shard, columns=["episode_index", "frame_index", *keys]) for shard in shards])
    episodes, frames = table.column("episode_index").to_numpy(), table.column("frame_index").to_numpy()
    order = np.lexsort((frames, episodes))
    episodes, frames = episodes[order], frames[order]
    columns = {}
    for key in keys:
        flat = pc.list_flatten(table.column(key)).to_numpy()
        width = int(features[key]["shape"][0])
        if len(flat) != width * len(episodes):
            raise DatasetError(f"Column '{key}' has missing values")
        columns[key] = flat.reshape(-1, width).astype(np.float64)[order]
    if columns:
        _check_frames(episodes, frames, columns)
    return episodes, columns


def _check_frames(episodes: np.ndarray, frames: np.ndarray, columns: dict[str, np.ndarray]) -> None:
    """Every episode must have the frames 0, 1, 2, ... once each, with finite values and real rotations."""
    _, starts, counts = np.unique(episodes, return_index=True, return_counts=True)
    expected = np.arange(len(frames)) - np.repeat(starts, counts)
    wrong = sorted({int(e) for e in episodes[frames != expected]})
    if wrong:
        raise DatasetError(f"Episode(s) {wrong[:10]}: frame_index does not count 0, 1, 2, ...; frames are missing or repeated")
    for key, values in columns.items():
        bad = ~np.isfinite(values).all(axis=1)
        if key.startswith(OBJECT_ORIENTATION_KEY_PREFIX):
            bad |= np.abs(np.linalg.norm(values, axis=1) - 1.0) > 0.01
        if bad.any():
            raise DatasetError(f"Column '{key}', episode(s) {sorted({int(e) for e in episodes[bad]})[:10]}: values are not finite, or a quaternion does not have length 1")


def read_transports(root: str | Path) -> dict[int, list[Transport]]:
    """Episode index -> its transports. Empty lists when nothing with an orientation and a bounding box was carried.

    Returns an empty dict for datasets without the orientation and bounding box columns.
    """
    episodes, columns = read_columns(root, (OBJECT_POSITION_KEY_PREFIX, OBJECT_ORIENTATION_KEY_PREFIX, BOUNDING_BOX_KEY_PREFIX))

    def names(prefix: str) -> set[str]:
        return {k[len(prefix) :] for k in columns if k.startswith(prefix)}

    described = sorted(names(OBJECT_POSITION_KEY_PREFIX) & names(OBJECT_ORIENTATION_KEY_PREFIX) & names(BOUNDING_BOX_KEY_PREFIX))
    if not described:
        return {}
    result: dict[int, list[Transport]] = {}
    indices, starts = np.unique(episodes, return_index=True)
    for index, start, end in zip(indices, starts, [*starts[1:], len(episodes)]):
        rows = slice(int(start), int(end))
        position = {n: columns[OBJECT_POSITION_KEY_PREFIX + n][rows] for n in described}
        rotation = {n: columns[OBJECT_ORIENTATION_KEY_PREFIX + n][rows] for n in described}
        rotation = {n: q / np.linalg.norm(q, axis=1, keepdims=True) for n, q in rotation.items()}
        outline = {n: footprint_corners(position[n][:, :2], rotation[n], columns[BOUNDING_BOX_KEY_PREFIX + n][start]) for n in described}
        result[int(index)] = [
            Transport(
                carried,
                other,
                float(clearance(outline[carried], outline[other]).min()),
                float(tilt_degrees(rotation[carried]).max()),
                float(np.linalg.norm(outline[other] - outline[other][0], axis=-1).max()),
            )
            for carried in described
            if np.linalg.norm(position[carried] - position[carried][0], axis=1).max() > MOVED
            for other in described
            if other != carried
        ]
    return result
