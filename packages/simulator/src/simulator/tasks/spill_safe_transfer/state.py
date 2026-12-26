"""State of the spill-safe transfer task, read from a running scene.

Used by the experts and by the termination terms. Needs only ``isaaclab.utils.math``,
so the experts can also be run against another physics engine.
"""

from __future__ import annotations

import math

import torch
from isaaclab.utils.math import quat_apply

from .geometry import COASTER, ITEMS, MUG, Box, Item, clearance, footprint_corners, seen_from_above, yaw_from_quat

MUG_NAME, COASTER_NAME = "mug", "coaster"
MAX_REST_TILT = math.radians(10.0)
REST_GAP = 0.003
"""The mug stands on the coaster when its underside is this close to the coaster's top (m); at rest the simulator leaves less than 0.1 mm."""
REST_SPEED = 0.02
REST_SPIN = 0.5
"""A mug that moves faster than this (m/s, rad/s) is not at rest."""
HAND_AWAY = 0.22
"""The hand has left when it is this far from the mug's root (m); while it holds the mug the distance is 0.16."""


def items_of(env) -> tuple[Item, ...]:
    """Every item of the scene: the one on the desk and those on the shelf (``env.cfg.item_names``)."""
    return tuple(ITEMS[name] for name in env.cfg.item_names)


yaw_of = yaw_from_quat


def tilt_of(quat: torch.Tensor) -> torch.Tensor:
    """Angle between the object's z axis and the vertical (rad)."""
    up = torch.zeros(quat.shape[0], 3, device=quat.device, dtype=quat.dtype)
    up[:, 2] = 1.0
    return torch.acos(quat_apply(quat, up)[:, 2].clamp(-1.0, 1.0))


def footprint_of(env, name: str, box: Box) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Position (N, 2), yaw (N,) and footprint (N, 4) of an object as it stands or leans now."""
    data = env.scene[name].data
    return data.root_pos_w[:, :2], yaw_of(data.root_quat_w), seen_from_above(box, data.root_quat_w)


def item_clearance(env, item: Item) -> torch.Tensor:
    """(N,) distance between the footprints of the mug and of ``item`` (m); negative when they overlap."""
    return clearance(*footprint_of(env, MUG_NAME, MUG.box), *footprint_of(env, item.name, item.box))


def item_corners(env, item: Item) -> torch.Tensor:
    """(N, 4, 2) corners of the item's footprint in the world."""
    return footprint_corners(*footprint_of(env, item.name, item.box))


def mug_tilt(env) -> torch.Tensor:
    return tilt_of(env.scene[MUG_NAME].data.root_quat_w)


def mug_on_coaster(env, xy_tolerance: float = COASTER.radius - MUG.radius) -> torch.Tensor:
    """(N,) bool: the mug touches the coaster, upright (within 10 degrees), with its whole base on it."""
    mug, coaster = env.scene[MUG_NAME].data, env.scene[COASTER_NAME].data
    offset = mug.root_pos_w - coaster.root_pos_w
    ok = torch.linalg.norm(offset[:, :2], dim=1) <= xy_tolerance
    ok = ok & (torch.abs(offset[:, 2] - COASTER.thickness) <= REST_GAP)
    return ok & (tilt_of(mug.root_quat_w) <= MAX_REST_TILT)


def released(env, opening: float = MUG.radius + 0.004) -> torch.Tensor:
    """(N,) bool: both fingers are further out than the mug's wall, or the hand has left."""
    robot = env.scene["robot"]
    hand = robot.data.body_pos_w[:, robot.find_bodies("panda_hand")[0][0]]
    away = torch.linalg.norm(hand - env.scene[MUG_NAME].data.root_pos_w, dim=1) > HAND_AWAY
    return (robot.data.joint_pos[:, -2:].min(dim=1).values > opening) | away


def standing_on_coaster(env) -> torch.Tensor:
    """(N,) bool: on the coaster, let go and not moving at this moment. The monitor asks for this to last (``mdp.py``)."""
    mug = env.scene[MUG_NAME].data
    still = (torch.linalg.norm(mug.root_lin_vel_w, dim=1) <= REST_SPEED) & (torch.linalg.norm(mug.root_ang_vel_w, dim=1) <= REST_SPIN)
    return mug_on_coaster(env) & released(env) & still
