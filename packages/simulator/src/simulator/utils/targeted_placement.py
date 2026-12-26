"""Start poses inside chosen regions, for episodes that are recorded to fill a gap (project extension).

``randomize_objects_apart`` draws every object from one range. After ``store.py compare`` has shown where
the policy fails, the next episodes should start there: in some cells of an object's area, or at some
values of a relation between objects ("cups 0.35 to 0.41 m apart"). A dataset configuration lists such
regions as ``targets``:

    "targets": [
      {"weight": 2, "objects": {"blue_cup": {"x": [8.80, 8.85], "y": [6.53, 6.58]}}},
      {"weight": 1, "relation": {"kind": "distance", "objects": ["blue_cup", "pink_cup"], "range": [0.35, 0.41]}}
    ]

Every episode picks one region with probability proportional to its weight. Objects that the region does not
mention keep the ranges of the configuration. The relations are those of the Scene Relation axis. An object of a
relation may be placed by a later reset event, as the item between mug and coaster is
(``spill_safe_transfer/mdp.py``); that event asks ``relation_of_episode`` which values are wanted.

``choose_offsets`` needs only the standard library, so it can be tested without a simulator.
"""

from __future__ import annotations

import math
import random

KINDS = {"distance": 2, "offset": 3}


def relation_value(kind: str, points: list[tuple[float, float]]) -> float:
    """``distance``: between two objects; ``offset``: of the third from the way first -> second, positive on the left."""
    if kind == "distance":
        return math.dist(points[0], points[1])
    (ax, ay), (bx, by), (ox, oy) = points
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)
    return (dx * (oy - ay) - dy * (ox - ax)) / length if length >= 1e-6 else math.nan  # nan: inside no range


def choose_offsets(
    rng: random.Random, defaults: dict[str, tuple[float, float]], pose_ranges: dict[str, dict[str, tuple[float, float]]],
    targets: list[dict], min_distance: float, max_retries: int,
) -> tuple[dict[str, dict[str, float]], int]:
    """Offsets from the default poses for one episode, and the index of the region they come from.

    ``pose_ranges`` and the regions' ``objects`` are offsets from ``defaults``. A relation is checked here when all its
    objects are placed here. Raises when a region cannot be hit: an episode from somewhere else would hide the mistake.
    """
    index = rng.choices(range(len(targets)), weights=[t.get("weight", 1.0) for t in targets])[0]
    target = targets[index]
    ranges = {name: {**r, **target.get("objects", {}).get(name, {})} for name, r in pose_ranges.items()}
    relation = target.get("relation")
    if relation is not None and not set(relation["objects"]) <= set(ranges):
        relation = None  # the event that places the missing object checks it
    names = list(ranges)
    for _ in range(max_retries):
        offsets = {name: {key: rng.uniform(low, high) for key, (low, high) in r.items()} for name, r in ranges.items()}
        xy = {name: (defaults[name][0] + o.get("x", 0.0), defaults[name][1] + o.get("y", 0.0)) for name, o in offsets.items()}
        if any(math.dist(xy[a], xy[b]) < min_distance for i, a in enumerate(names) for b in names[i + 1 :]):
            continue
        if holds(relation, xy):
            return offsets, index
    raise RuntimeError(f"no start pose found in {max_retries} tries for target {index}: {target}")


def holds(relation: dict | None, places: dict[str, tuple[float, float]]) -> bool:
    """Whether objects at these places have a relation inside the wanted range; without a relation every place will do."""
    return relation is None or relation["range"][0] <= relation_value(relation["kind"], [places[n] for n in relation["objects"]]) <= relation["range"][1]


def relation_of_episode(env, env_id: int, name: str) -> dict | None:
    """The relation that the running episode's region asks for, if it is about the object ``name``."""
    relation = getattr(env, "_target_of_episode", {}).get(env_id, {}).get("relation")
    return relation if relation is not None and name in relation["objects"] else None


def reset_objects_in_targets(env, env_ids, pose_ranges, min_distance: float, max_retries: int, targets: list[dict], seed: int) -> None:
    """Reset event with the parameters of ``reset_objects_apart`` plus the regions. For recording only."""
    import torch
    from isaaclab.utils import math as math_utils

    if not hasattr(env, "_target_rng"):
        env._target_rng, env._target_of_episode = random.Random(seed), {}
    for env_id in env_ids.tolist():
        row = torch.tensor([env_id], device=env.device)
        defaults = {name: env.scene[name].data.default_root_state[env_id] for name in pose_ranges}
        offsets, index = choose_offsets(
            env._target_rng, {name: tuple(root[:2].tolist()) for name, root in defaults.items()}, pose_ranges, targets, min_distance, max_retries
        )
        env._target_of_episode[env_id] = targets[index]
        for name, offset in offsets.items():
            root = defaults[name].unsqueeze(0)
            shift = torch.tensor([[offset.get(k, 0.0) for k in ("x", "y", "z")]], device=env.device, dtype=root.dtype)
            angles = [torch.tensor([offset.get(k, 0.0)], device=env.device, dtype=root.dtype) for k in ("roll", "pitch", "yaw")]
            position = root[:, 0:3] + env.scene.env_origins[row] + shift
            orientation = math_utils.quat_mul(root[:, 3:7], math_utils.quat_from_euler_xyz(*angles))
            env.scene[name].write_root_pose_to_sim(torch.cat([position, orientation], dim=-1), env_ids=row)
            env.scene[name].write_root_velocity_to_sim(root[:, 7:13], env_ids=row)
