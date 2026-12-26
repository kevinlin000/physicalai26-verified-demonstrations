"""Shared by the tests of the project extensions: loading files by path and synthetic datasets with whole trajectories."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import random
import sys
import types
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
SIMULATOR = ROOT / "packages" / "simulator" / "src" / "simulator"
SPILL, CUP = ROOT / "my_specs" / "spill_safe_transfer", ROOT / "my_specs" / "cup_stacking"


def load(path: Path, name: str | None = None):
    """Import a file by path: the packages around it need Isaac Lab, the file itself does not."""
    name = name or f"_project_{path.stem}"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def load_task():
    """The task's ``geometry``, ``state`` and ``mdp`` modules, with stand-ins for the three names they import from Isaac Lab."""
    if "_spill_task" not in sys.modules:

        def quat_apply(q, v):
            t = 2.0 * torch.linalg.cross(q[:, 1:], v)
            return v + q[:, :1] * t + torch.linalg.cross(q[:, 1:], t)

        class ManagerTermBase:
            def __init__(self, cfg, env):
                self.cfg, self._env = cfg, env

            @property
            def num_envs(self):
                return self._env.num_envs

        stand_ins = {
            "isaaclab": types.ModuleType("isaaclab"), "isaaclab.utils": types.ModuleType("isaaclab.utils"),
            "isaaclab.utils.math": types.SimpleNamespace(quat_apply=quat_apply),
            "isaaclab.managers": types.SimpleNamespace(ManagerTermBase=ManagerTermBase),
        }
        kept = {name: sys.modules.get(name) for name in stand_ins}
        sys.modules.update(stand_ins)
        try:
            package = types.ModuleType("_spill_task")
            package.__path__ = [str(SIMULATOR / "tasks" / "spill_safe_transfer")]
            sys.modules["_spill_task"] = package
            for name in ("geometry", "state", "mdp"):
                setattr(package, name, load(SIMULATOR / "tasks" / "spill_safe_transfer" / f"{name}.py", f"_spill_task.{name}"))
        finally:
            for name, module in kept.items():
                sys.modules.pop(name) if module is None else sys.modules.__setitem__(name, module)
    return sys.modules["_spill_task"]


def start_ranges(path: Path) -> dict[str, dict[str, dict[str, tuple[float, float]]]]:
    """Class -> the start ranges that it sets, read from the source: importing a task configuration needs Isaac Lab."""
    return {
        node.name: {s.target.id: ast.literal_eval(s.value) for s in node.body if isinstance(s, ast.AnnAssign) and s.target.id.endswith("_start")}
        for node in ast.parse(path.read_text()).body if isinstance(node, ast.ClassDef)
    }


geometry = load_task().geometry
paths = load(SIMULATOR / "datagen" / "state_machine" / "paths.py")

# ---- Synthetic datasets ------------------------------------------------------------------

UPRIGHT = (1.0, 0.0, 0.0, 0.0)
BOXES = {
    "mug": (-0.03, 0.05, -0.03, 0.03, 0.0, 0.08), "laptop": (-0.10, 0.10, -0.12, 0.12, 0.0, 0.15), "keyboard": (-0.06, 0.06, -0.13, 0.13, 0.0, 0.02),
    "towel": (-0.08, 0.08, -0.11, 0.11, 0.0, 0.02), "tablet": (-0.08, 0.08, -0.11, 0.11, 0.0, 0.01),
}
"""Bounding boxes in round numbers; the mug's handle points away from the robot and reaches 2 cm further than its body."""
SHELF = {"laptop": (2.6, -0.6), "keyboard": (2.6, -0.2), "towel": (2.6, 0.2)}


def yaw(angle: float) -> tuple[float, float, float, float]:
    return (math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2))


def roll(angle: float) -> tuple[float, float, float, float]:
    return (math.cos(angle / 2), math.sin(angle / 2), 0.0, 0.0)


def random_turns(rng, n: int, tilt: float):
    """(n, 4) quaternions: any yaw, and a tilt of at most ``tilt`` (rad) in any direction."""
    import numpy as np

    yaws, axes, tilts = rng.uniform(-math.pi, math.pi, n), rng.uniform(-math.pi, math.pi, n), rng.uniform(0, tilt, n)
    c, s, ct, st = np.cos(yaws / 2), np.sin(yaws / 2), np.cos(tilts / 2), np.sin(tilts / 2)
    x, y = st * np.cos(axes), st * np.sin(axes)
    return np.stack([ct * c, x * c + y * s, y * c - x * s, ct * s], axis=1)


def write_trajectories(root: Path, episodes: list[dict[str, list[tuple]]], shards: int = 1, shuffle: bool = False, extended: bool = True, change=None) -> Path:
    """episodes[i][object] = [(x, y, quaternion), ...] per frame. Coasters get a position only. ``change(columns)`` can damage the data."""
    names = sorted(episodes[0])
    described = [n for n in names if n in BOXES] if extended else []
    columns: dict[str, list] = {"episode_index": [], "frame_index": []}
    for n in names:
        columns[f"object_position.{n}"] = []
    for n in described:
        columns[f"object_orientation.{n}"], columns[f"bounding_box.{n}"] = [], []
    for e, objects in enumerate(episodes):
        for f in range(len(objects[names[0]])):
            columns["episode_index"].append(e)
            columns["frame_index"].append(f)
            for n in names:
                x, y, q = objects[n][f]
                columns[f"object_position.{n}"].append([x, y, 0.1])
                if n in described:
                    columns[f"object_orientation.{n}"].append(list(q))
                    columns[f"bounding_box.{n}"].append(list(BOXES[n]))
    if change is not None:
        change(columns)
    order = list(range(len(columns["episode_index"])))
    if shuffle:
        random.Random(0).shuffle(order)
    table = pa.table({k: pa.array([v[i] for i in order], None if "." not in k else pa.list_(pa.float32())) for k, v in columns.items()})
    features = {k: {"dtype": "float32", "shape": [len(v[0])], "names": None} for k, v in columns.items() if "." in k}
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v3.0", "fps": 60, "robot_type": "franka_panda", "features": features}))
    size = -(-table.num_rows // shards)
    for s in range(shards):
        pq.write_table(table.slice(s * size, size), root / "data" / "chunk-000" / f"file-{s:03d}.parquet")
    return root


def carry(way: list[tuple[float, float]], between: str | None = "laptop", at=(0.5, 0.0), turned: float = 0.0, tilt: float = 0.0, push: float = 0.0, steps: int = 40, shelf=()):
    """The mug travels along ``way``. ``between`` stands at ``at`` and is pushed by ``push`` metres on the way; the items of ``shelf`` stand aside."""
    points = paths.resample(torch.tensor([(x, y, 0.0) for x, y in way], dtype=torch.float64), steps)[0].tolist()
    episode = {
        "mug": [(x, y, roll(math.radians(tilt)) if 5 < i < 30 else UPRIGHT) for i, (x, y, _) in enumerate(points)],
        "coaster": [(way[-1][0], way[-1][1], UPRIGHT)] * steps,
        **{name: [(*SHELF[name], UPRIGHT)] * steps for name in shelf if name != between},
    }
    if between:
        episode[between] = [(at[0] + (push if i > 20 else 0.0), at[1], yaw(turned)) for i in range(steps)]
    return episode


AROUND = [(0.5, 0.3), (0.28, 0.2), (0.28, -0.2), (0.5, -0.3)]
"""Passes the laptop at x = 0.28: its footprint begins at 0.40 and the mug's handle reaches 5 cm, so 7 cm are left."""
OVER = [(0.5, 0.3), (0.5, -0.3)]


def write_runs(path: Path, runs: list[dict], **header) -> Path:
    head = {"type": "header", "version": 1, "eval_file": "eval/x.py", "eval_sha256": "0" * 64, "seed": 42, **header}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in [head, *({"type": "episode", "episode": i, **r} for i, r in enumerate(runs))]))
    return path


def run(mug, coaster, items: dict[str, tuple[float, float]], status: str, clearance: float | None = None, goal: bool = True, tilt: float = 5.0, shift: float = 0.0) -> dict:
    """One line of a rollout log. ``clearance`` is that of the first item; the others are far away."""
    factors = {"object_position": {"mug": [*mug, 0], "coaster": [*coaster, 0], **{name: [*xy, 0] for name, xy in items.items()}}}
    if clearance is not None:
        factors["transport"] = {"mug": {
            name: {"min_clearance": clearance if k == 0 else 2.0, "max_tilt": tilt, "obstacle_shift": shift if k == 0 else 0.0, "goal_reached": goal} for k, name in enumerate(items)
        }}
    return {"status": status, "factors": factors}


def store_cli():
    return load(ROOT / "scripts" / "store.py", "_store_cli")
