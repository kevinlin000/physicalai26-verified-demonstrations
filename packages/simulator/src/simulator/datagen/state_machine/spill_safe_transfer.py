"""Experts for the spill-safe transfer task: carry the mug to the coaster and keep, or ignore, the rule.

Both experts share every phase except the carry:

- ``SpillSafeTransferStateMachine`` takes the shortest way that keeps the rule: around an electronic item
  that is in the way, straight on when the way is free or something harmless lies there;
- ``StraightLineTransferStateMachine`` always moves in a straight line, at the same height and speed. It
  stands for a demonstrator who does not know the rule. Its attempts have to deliver the mug exactly as the
  other's have to, so a check that looks only at the start or the end of an episode cannot tell the two apart.
"""

from __future__ import annotations

import torch

from simulator.tasks.spill_safe_transfer.geometry import COASTER, MUG, plan_around
from simulator.tasks.spill_safe_transfer.state import COASTER_NAME, MUG_NAME, items_of, yaw_of

from .phased import CLOSE, FINGERTIP, OPEN, Phase, PhasedStateMachine

GRASP_DEPTH = 0.032
"""How far the fingertips reach below the rim (m)."""
GRASP_Z = MUG.height - GRASP_DEPTH + FINGERTIP
"""Hand height above the mug's root while grasping."""
HOVER = 0.10
CARRY_Z = 0.19
"""Height of the mug's underside while it is carried: above the laptop's lid (0.156 m)."""


class SpillSafeTransferStateMachine(PhasedStateMachine):
    """Expert that knows which items the mug must not pass over."""

    require_safe = True

    def plan(self) -> list[Phase]:
        return [
            Phase("hover", lambda env: self._above_mug(env, GRASP_Z + HOVER), OPEN, speed=0.24, tolerance=0.02),
            Phase("descend", lambda env: self._above_mug(env, GRASP_Z), OPEN, speed=0.12, tolerance=0.005, hold=4),
            Phase("close", lambda env: self._above_mug(env, GRASP_Z), CLOSE, min_steps=1, hold=20),
            Phase("lift", lambda env: self._raised(env), CLOSE, speed=0.16, tolerance=0.02),
            Phase("carry", lambda env: self._route(env), CLOSE, speed=0.15, tolerance=0.006, hold=4),
            Phase("lower", lambda env: self._mug_on_coaster(env, 0.002), CLOSE, speed=0.11, tolerance=0.004, hold=6),
            Phase("open", lambda env: self._mug_on_coaster(env, 0.002), OPEN, min_steps=1, hold=15),
            Phase("retreat", lambda env: self._retreat(env), OPEN, speed=0.15, tolerance=0.02, hold=10),
        ]

    def on_episode_start(self, env) -> None:
        n = env.num_envs
        self.routes = ["" for _ in range(n)]
        """Route of each environment in this episode: direct, near or far."""
        self._grasp_offset = torch.zeros(n, 3, device=env.device)

    def on_phase_start(self, env, phase: int, mask: torch.Tensor) -> None:
        if self.phases[phase].name == "lift":  # where the hand holds the mug, while the mug still stands on the desk
            hand = env.scene["robot"].data.body_pos_w[:, self._ee_idx]
            self._grasp_offset[mask] = (hand - env.scene[MUG_NAME].data.root_pos_w)[mask]

    def success_mask(self, env) -> torch.Tensor:
        """Delivered as the task defines it; with ``require_safe`` also: the rule was kept all the way."""
        monitor = env.transfer_monitor
        return monitor.delivered & monitor.safe() if self.require_safe else monitor.delivered

    # ---- Goals of the hand (world) ------------------------------------------------------

    def _above_mug(self, env, height: float) -> torch.Tensor:
        goal = env.scene[MUG_NAME].data.root_pos_w.clone()
        goal[:, 2] += height
        return goal

    def _raised(self, env) -> torch.Tensor:
        goal = self._path[:, -1].clone()
        goal[:, 2] = env.scene.env_origins[:, 2] + CARRY_Z + GRASP_Z
        return goal

    def _route(self, env) -> torch.Tensor:
        """Way points of the hand from above the mug's start to above the coaster."""
        origins = env.scene.env_origins
        mug = env.scene[MUG_NAME].data.root_pos_w - origins
        mug_yaw = yaw_of(env.scene[MUG_NAME].data.root_quat_w)
        goal = env.scene[COASTER_NAME].data.root_pos_w - origins
        items = [(item, env.scene[item.name].data) for item in items_of(env)]
        way_points = []
        for i in range(env.num_envs):
            placed = [
                (item, tuple((data.root_pos_w[i, :2] - origins[i, :2]).tolist()), float(yaw_of(data.root_quat_w[i : i + 1]))) for item, data in items
            ]
            points, route = self._plan_one(tuple(mug[i, :2].tolist()), tuple(goal[i, :2].tolist()), float(mug_yaw[i]), placed)
            self.routes[i] = route
            way_points.append(points)
        longest = max(len(points) for points in way_points)
        xy = torch.tensor([p + [p[-1]] * (longest - len(p)) for p in way_points], device=env.device, dtype=mug.dtype)
        path = torch.zeros(env.num_envs, longest, 3, device=env.device, dtype=mug.dtype)
        path[..., :2] = xy + self._grasp_offset[:, None, :2] + origins[:, None, :2]
        path[..., 2] = self._path[:, -1, 2].unsqueeze(1)
        return path

    def _plan_one(self, start, goal, mug_yaw, items) -> tuple[list[tuple[float, float]], str]:
        return plan_around(start, goal, mug_yaw, items)

    def _mug_on_coaster(self, env, gap: float) -> torch.Tensor:
        goal = env.scene[COASTER_NAME].data.root_pos_w + self._grasp_offset
        goal[:, 2] += COASTER.thickness + gap
        return goal

    def _retreat(self, env) -> torch.Tensor:
        goal = self._path[:, -1].clone()
        goal[:, 2] += 0.12
        return goal


class StraightLineTransferStateMachine(SpillSafeTransferStateMachine):
    """Expert that ignores the rule: same phases, straight carry, judged by the delivery alone."""

    require_safe = False

    def _plan_one(self, start, goal, mug_yaw, items) -> tuple[list[tuple[float, float]], str]:
        return [goal], "direct"
