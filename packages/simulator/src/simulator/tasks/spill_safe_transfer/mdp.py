"""Termination terms of the spill-safe transfer task.

The provided tasks judge one moment: the positions when the episode ends. This task
also has a rule for the way there, so a monitor watches every step. An episode ends

- ``success``: delivered, and the rule was kept all the way (``terminated``);
- ``unsafe_delivery``: delivered, but the rule was broken (``truncated``, a failure);
- ``mug_toppled``: the mug lies on its side, nothing can be delivered any more (``truncated``);
- ``time_out``.

Delivered means: the mug has now been standing on the coaster, let go and at rest, for ``REST_STEPS`` steps.
A mug that is still falling onto the coaster or tipping over is not delivered, and one that is pushed again
afterwards is no longer delivered.

``scripts/rollout.py`` counts ``terminated`` as a success and ``truncated`` as a failure,
which is why the two failure terms have ``time_out=True``.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from isaaclab.managers import ManagerTermBase

from .geometry import MAX_TILT
from .state import COASTER_NAME, MUG_NAME, item_clearance, item_corners, items_of, mug_tilt, standing_on_coaster

REST_STEPS = 15
"""A quarter of a second at 60 Hz."""
MAX_DEVICE_SHIFT = 0.005
"""A device that moved further than this (m) was pushed."""
SETTLE_STEPS = 5
"""Shifts are measured from here on. In the first step after a reset PhysX moves an item that it finds on the desk by about 1 mm
and turns it a little: up to 4.3 mm at a corner in 50 recordings, with the hand far away. A recording does not store these steps."""


class TransferMonitor(ManagerTermBase):
    """Watches the whole episode of every environment. As a termination term it never ends one.

    It is registered as the first task-specific term, so the other terms of the same step read
    up-to-date values from ``env.transfer_monitor``. It measures every item of the scene; the rule
    is only about the electronic ones.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n, device = env.num_envs, env.device
        self.items = items_of(env)
        k = len(self.items)
        self.protected = torch.tensor([item.electronic for item in self.items], dtype=torch.bool, device=device)
        self.min_clearance = torch.full((n, k), float("inf"), device=device)
        self.shift = torch.zeros(n, k, device=device)
        """How far a corner of the item's footprint moved: covers pushing and turning."""
        self.max_tilt = torch.zeros(n, device=device)
        self.rest_steps = torch.zeros(n, dtype=torch.long, device=device)
        self.delivered = torch.zeros(n, dtype=torch.bool, device=device)
        self.steps = torch.zeros(n, dtype=torch.long, device=device)
        self._start = torch.zeros(n, k, 4, 2, device=device)
        self.finished: dict[int, dict] = {}
        """Values of the first episode that ended in each environment since the last explicit reset (rollout)."""
        env.transfer_monitor = self

    def _corners(self, env) -> torch.Tensor:
        """(N, K, 4, 2) corners of the items' footprints."""
        return torch.stack([item_corners(env, item) for item in self.items], dim=1)

    def __call__(self, env) -> torch.Tensor:
        if self.items:
            self.min_clearance = torch.minimum(self.min_clearance, torch.stack([item_clearance(env, item) for item in self.items], dim=1))
            corners = self._corners(env)
            self._start = torch.where((self.steps < SETTLE_STEPS)[:, None, None, None], corners.to(self._start.dtype), self._start)
            moved = torch.linalg.norm(corners - self._start, dim=-1).max(dim=-1).values
            self.shift = torch.maximum(self.shift, moved)
        self.max_tilt = torch.maximum(self.max_tilt, mug_tilt(env))
        self.rest_steps = torch.where(standing_on_coaster(env), self.rest_steps + 1, torch.zeros_like(self.rest_steps))
        self.delivered = self.rest_steps >= REST_STEPS
        self.steps = self.steps + 1
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """Called after the reset events."""
        ids = range(self.num_envs) if env_ids is None or isinstance(env_ids, slice) else [int(i) for i in env_ids]
        if getattr(self._env, "_rollout_explicit_reset", False):
            self.finished.clear()
        else:
            for i in ids:
                if int(self.steps[i]) > 0:
                    self.finished.setdefault(i, self.values(i))
        rows = torch.tensor(list(ids), dtype=torch.long, device=self.max_tilt.device)
        self.min_clearance[rows] = float("inf")
        for values in (self.shift, self.max_tilt, self.rest_steps, self.delivered, self.steps):
            values[rows] = 0

    def values(self, env_id: int) -> dict:
        """Largest tilt (degrees), whether the mug was delivered, and per item the smallest clearance and the shift (m)."""
        return {
            "max_tilt": float(torch.rad2deg(self.max_tilt[env_id])),
            "delivered": bool(self.delivered[env_id]),
            "items": {
                item.name: {"min_clearance": float(self.min_clearance[env_id, k]), "shift": float(self.shift[env_id, k])}
                for k, item in enumerate(self.items)
            },
        }

    def episode_values(self, env_id: int) -> dict:
        """Values of the episode that rollout counts: the first one that ended, or the running one."""
        return self.finished.get(env_id) or self.values(env_id)

    def safe(self) -> torch.Tensor:
        """(N,) bool: so far the mug was never above an electronic item, never tilted enough to spill, and none of them was pushed."""
        kept = (self.min_clearance >= 0.0) & (self.shift <= MAX_DEVICE_SHIFT)
        return (kept | ~self.protected).all(dim=1) & (self.max_tilt <= MAX_TILT)


def safe_delivery(env) -> torch.Tensor:
    return env.transfer_monitor.delivered & env.transfer_monitor.safe()


def unsafe_delivery(env) -> torch.Tensor:
    return env.transfer_monitor.delivered & ~env.transfer_monitor.safe()


def mug_toppled(env, angle: float = 1.05) -> torch.Tensor:
    return mug_tilt(env) > angle


def place_the_item(env, env_ids: torch.Tensor, name: str, y: tuple[float, float], yaw: tuple[float, float], offset=None, x=None) -> None:
    """Reset event: put the item on the desk, after the mug and the coaster have been placed.

    With ``offset`` the item stands in the way: ``y`` is where along the way, and ``offset`` how far beside the straight line from
    mug to coaster, both along the axes of the desk (m). With ``x`` it stands at a fixed place instead. ``yaw`` in radians.

    In a rollout the numbers depend on the seed and the episode only, not on the item. The provided reset draws one random
    stream per object name, so a laptop and a towel would stand at different places in episode k; here the evaluations with a
    laptop, a towel or a tablet differ in the item and in nothing else.

    A recording that fills a gap (``targeted_placement``) can ask for a certain distance from the straight way: then the item is
    drawn from the same ranges until it stands there.
    """
    from isaaclab.utils import math as math_utils

    from simulator.utils import domain_randomization as randomization
    from simulator.utils.targeted_placement import holds, relation_of_episode

    ranges = (x if offset is None else offset, y, yaw)
    low, high = (tuple(r[k] for r in ranges) for k in (0, 1))
    asset = env.scene[name]
    for env_id in env_ids.tolist():
        episode = randomization._rollout_episode_id(env, env_id)
        origin = env.scene.env_origins[env_id]
        start, goal = ((env.scene[n].data.root_pos_w[env_id] - origin)[:2].tolist() for n in (MUG_NAME, COASTER_NAME))
        wanted = relation_of_episode(env, env_id, name) if episode is None else None
        for _ in range(1000):
            if episode is None:
                sample = math_utils.sample_uniform(torch.tensor(low, device=env.device), torch.tensor(high, device=env.device), (3,), env.device)
            else:
                sample = randomization._episode_torch_sample(env, "object:between", episode, (*low, 0.0, 0.0, 0.0), (*high, 0.0, 0.0, 0.0))
            place = sample[:2].tolist()
            if offset is not None:
                place[0] += start[0] + (place[1] - start[1]) / (goal[1] - start[1]) * (goal[0] - start[0])
            if holds(wanted, {MUG_NAME: start, COASTER_NAME: goal, name: place}):
                break
        else:
            raise RuntimeError(f"the {name} cannot stand where the recording wants it: {wanted}")
        row = torch.tensor([env_id], device=env.device)
        position = asset.data.default_root_state[row, 0:3] + origin
        position[0, :2] = torch.tensor(place, device=env.device, dtype=position.dtype) + origin[:2]
        zero = torch.zeros(1, device=env.device)
        orientation = math_utils.quat_from_euler_xyz(zero, zero, sample[2:3])
        asset.write_root_pose_to_sim(torch.cat([position, orientation], dim=-1), env_ids=row)
        asset.write_root_velocity_to_sim(torch.zeros(1, 6, device=env.device), env_ids=row)
