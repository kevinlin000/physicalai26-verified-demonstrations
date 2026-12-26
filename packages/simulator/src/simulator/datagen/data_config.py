"""Dataset configurations: one JSON file says how a dataset was recorded.

    python scripts/datagen/generate.py --data_config configs/datasets/<name>.json --record ...

The file holds everything that decides which episodes are recorded, so a dataset can be recorded
again from its configuration:

    {
      "task": "HCIS-CupStacking-SingleArm-v0",
      "expert": "paced",
      "attempts": 200,
      "seed": 1001,
      "strict": true,
      "objects": {
        "blue_cup": {"x": [8.77, 9.03], "y": [6.35, 6.61]},
        "pink_cup": {"x": [8.97, 9.23], "y": [6.35, 6.61]}
      },
      "min_distance": 0.11,
      "max_retries": 100,
      "lights": {"rect_light": {"intensity": [2300, 8200], "color_temperature": [2900, 6600]}},
      "wording": {"name": 0.99, "color": 0.01}
    }

``objects`` are start ranges in the environment's frame (metres, radians for ``yaw``), the same numbers
as in a spec's ``cp:areaXMin`` ... ``cp:areaYMax``. ``targets`` limits the episodes to chosen regions
(``simulator.utils.targeted_placement``). Everything except ``task`` is optional; what is left out keeps
the value of the task configuration.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from simulator.utils.targeted_placement import KINDS, reset_objects_in_targets

_KEYS = {
    "task", "expert", "attempts", "seed", "strict", "objects", "min_distance", "max_retries", "lights", "wording", "targets", "keep_failed", "comment",
}


@dataclass
class DataConfig:
    path: str
    task: str
    expert: str | None = None
    attempts: int | None = None
    seed: int | None = None
    strict: bool = False
    objects: dict[str, dict[str, tuple[float, float]]] = field(default_factory=dict)
    min_distance: float | None = None
    max_retries: int | None = None
    lights: dict[str, dict[str, tuple[float, float]]] = field(default_factory=dict)
    wording: dict[str, float] | None = None
    targets: list[dict] = field(default_factory=list)
    keep_failed: bool = False
    """Save failed attempts too. Only for looking at an expert, never for a dataset to train on."""
    content: dict = field(default_factory=dict)
    """The file without its comment; the attempt log keeps it, so a log says what it was recorded from."""


def _range(value, where: str) -> tuple[float, float]:
    if not (isinstance(value, (list, tuple)) and len(value) == 2 and all(isinstance(v, (int, float)) for v in value)):
        raise ValueError(f"{where}: expected [low, high], got {value!r}")
    low, high = float(value[0]), float(value[1])
    if low > high:
        raise ValueError(f"{where}: low {low:g} is above high {high:g}")
    return low, high


def _object_ranges(path, where: str, name: str, ranges: dict, need_xy: bool) -> dict[str, tuple[float, float]]:
    extra = sorted(set(ranges) - {"x", "y", "yaw"})
    if extra or (need_xy and not {"x", "y"} <= set(ranges)):
        raise ValueError(f"{path}: {where}.{name} needs x and y, and may have yaw; got {sorted(ranges)}")
    return {key: _range(value, f"{path}: {where}.{name}.{key}") for key, value in ranges.items()}


def _target(path, index: int, target: dict) -> dict:
    where = f"targets[{index}]"
    if set(target) - {"weight", "objects", "relation", "comment"} or not ({"objects", "relation"} & set(target)):
        raise ValueError(f"{path}: {where} needs 'objects' or 'relation', and may have 'weight'; got {sorted(target)}")
    result = {"weight": float(target.get("weight", 1.0))}
    if result["weight"] <= 0:
        raise ValueError(f"{path}: {where}: weight must be positive")
    if "objects" in target:
        result["objects"] = {name: _object_ranges(path, f"{where}.objects", name, ranges, False) for name, ranges in target["objects"].items()}
    if "relation" in target:
        relation = target["relation"]
        if KINDS.get(relation.get("kind")) != len(set(relation.get("objects", []))) or len(set(relation["objects"])) != len(relation["objects"]):
            raise ValueError(f"{path}: {where}: relation needs kind 'distance' with 2 different objects or 'offset' with 3, got {relation}")
        result["relation"] = {"kind": relation["kind"], "objects": list(relation["objects"]), "range": _range(relation.get("range"), f"{path}: {where}.range")}
    return result


def load_data_config(path: str | Path) -> DataConfig:
    data = json.loads(Path(path).read_text())
    unknown = sorted(set(data) - _KEYS)
    if unknown:
        raise ValueError(f"{path}: unknown keys {unknown}; allowed: {sorted(_KEYS)}")
    if "task" not in data:
        raise ValueError(f"{path}: 'task' is missing")
    for key in ("strict", "keep_failed"):
        if not isinstance(data.get(key, False), bool):
            raise ValueError(f"{path}: {key} must be true or false without quotes, got {data[key]!r}")
    if data.get("strict") and data.get("keep_failed"):
        raise ValueError(f"{path}: strict and keep_failed contradict each other")
    objects = {name: _object_ranges(path, "objects", name, ranges, True) for name, ranges in data.get("objects", {}).items()}
    lights = {}
    for name, ranges in data.get("lights", {}).items():
        if set(ranges) != {"intensity", "color_temperature"}:
            raise ValueError(f"{path}: lights.{name} needs intensity and color_temperature, got {sorted(ranges)}")
        lights[name] = {key: _range(value, f"{path}: lights.{name}.{key}") for key, value in ranges.items()}
    return DataConfig(
        path=str(path),
        task=data["task"],
        expert=data.get("expert"),
        attempts=data.get("attempts"),
        seed=data.get("seed"),
        strict=data.get("strict", False),
        objects=objects,
        min_distance=data.get("min_distance"),
        max_retries=data.get("max_retries"),
        lights=lights,
        wording=data.get("wording"),
        targets=[_target(path, i, target) for i, target in enumerate(data.get("targets", []))],
        keep_failed=data.get("keep_failed", False),
        content={k: v for k, v in data.items() if k != "comment"},
    )


def _event_params(env_cfg, func_name: str) -> list[dict]:
    """The ``params`` of every reset event whose function has this name."""
    return [
        term.params
        for term in vars(env_cfg.events).values()
        if term is not None and getattr(getattr(term, "func", None), "__name__", "") == func_name
    ]


def apply_data_config(env_cfg, config: DataConfig) -> None:
    """Write the ranges of ``config`` into the reset events of an environment configuration."""
    if config.objects or config.min_distance is not None or config.max_retries is not None or config.targets:
        params = _event_params(env_cfg, "reset_objects_apart")
        if len(params) != 1:
            raise ValueError(f"expected one randomize_objects_apart event in the task, found {len(params)}")
        params = params[0]
        unknown = sorted(set(config.objects) - set(params["pose_ranges"]))
        if unknown:
            raise ValueError(f"{config.path}: the task does not randomize {unknown}; it has {sorted(params['pose_ranges'])}")

        def relative(name: str, ranges: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
            """Ranges in the environment's frame as offsets from the object's default position."""
            position = getattr(env_cfg.scene, name).init_state.pos
            centre = {"x": position[0], "y": position[1]}
            return {key: (low - centre.get(key, 0.0), high - centre.get(key, 0.0)) for key, (low, high) in ranges.items()}

        for name, ranges in config.objects.items():
            params["pose_ranges"][name] = {**params["pose_ranges"][name], **relative(name, ranges)}
        if config.min_distance is not None:
            params["min_distance"] = float(config.min_distance)
        if config.max_retries is not None:
            params["max_retries"] = int(config.max_retries)
        if config.targets:
            placed = {p["name"] for p in _event_params(env_cfg, "place_the_item") if p.get("offset") is not None}
            for t in config.targets:  # the item that a task puts beside the straight way can be the subject of a relation, not of a region
                unknown = (set(t.get("objects", {})) - set(params["pose_ranges"])) | (set(t.get("relation", {}).get("objects", [])[:2]) - set(params["pose_ranges"]))
                unknown |= set(t.get("relation", {}).get("objects", [])[2:]) - set(params["pose_ranges"]) - placed
                if unknown:
                    raise ValueError(f"{config.path}: targets name {sorted(unknown)}; the task randomizes {sorted({*params['pose_ranges'], *placed})}")
            term = next(t for t in vars(env_cfg.events).values() if getattr(t, "params", None) is params)
            term.func = reset_objects_in_targets
            params["targets"] = [{**t, "objects": {name: relative(name, r) for name, r in t.get("objects", {}).items()}} for t in config.targets]
            params["seed"] = int(env_cfg.seed)
            params["max_retries"] = max(params["max_retries"], 10000)  # a region can be small
    for name, ranges in config.lights.items():
        params = [p for p in _event_params(env_cfg, "randomize_light") if p["asset_cfg"].name == name]
        if len(params) != 1:
            raise ValueError(f"{config.path}: the task has {len(params)} light events for '{name}', expected one")
        params[0]["intensity_range"] = ranges["intensity"]
        params[0]["color_temperature_range"] = ranges["color_temperature"]
    if config.wording is not None:
        params = _event_params(env_cfg, "choose_object_references")
        if len(params) != 1:
            raise ValueError(f"expected one choose_object_reference_forms event in the task, found {len(params)}")
        params[0]["weights"] = dict(config.wording)
        env_cfg.reference_weights = dict(config.wording)
