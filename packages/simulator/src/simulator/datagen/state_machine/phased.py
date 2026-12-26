"""Phased state machines whose environments run on their own clocks (project extension).

The course's experts follow a fixed timetable: phase *k* lasts the same number of
steps in every episode and in every environment. The hand, however, has a top
speed. The arm is driven by joint position targets ``q + dq`` with stiffness 80
and damping 10, so a Cartesian step of ``d`` metres makes the hand travel at
about ``80 / 10 * d`` m/s. With the experts' clamp of 1.8 cm that is 0.144 m/s:
a phase of 120 steps (2 s) covers about 0.29 m, and an episode that needs more
is released short of the target.

``PhasedStateMachine`` removes the timetable:

- every environment has its own phase and step counter, so ``--num_envs N``
  does not make one episode wait for another;
- each phase is a smooth path (minimum-jerk speed profile) whose duration follows
  from its length, and it ends when the hand has arrived;
- the step sent to the controller contains the path's velocity (feed-forward), a
  damping term on the velocity error and a slow integral of the position error,
  so the hand stays on the path instead of trailing it, does not overshoot, and
  does not sag under the object's weight. Tasks with a constraint on the path
  itself (``spill_safe_transfer``) depend on this.

The action is the course's: seven absolute joint position targets and one gripper
command. No joint gain is written here; they come from
``SingleArmFrankaTaskEnvCfg.use_joint_position_actions()``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from isaaclab.utils.math import (
    axis_angle_from_quat,
    matrix_from_quat,
    quat_apply,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
)

from leisaac.datagen.state_machine.base import StateMachineBase

from .paths import PATH_SAMPLES, minimum_jerk, resample, round_corners

OPEN, CLOSE = 1.0, -1.0
STEP_HZ = 60
EE_BODY = "panda_hand"
FINGERTIP = 0.1034
"""Distance from the ``panda_hand`` frame to the fingertips (m)."""
ARM_JOINTS = tuple(f"panda_joint{i}" for i in range(1, 8))
REST_JOINT_POS = {
    "panda_joint1": 0.0,
    "panda_joint2": -math.pi / 4.0,
    "panda_joint3": 0.0,
    "panda_joint4": -3.0 * math.pi / 4.0,
    "panda_joint5": 0.0,
    "panda_joint6": math.pi / 2.0,
    "panda_joint7": math.pi / 4.0,
    "panda_finger_joint1": 0.04,
    "panda_finger_joint2": 0.04,
}

DAMPING_OVER_STIFFNESS = 10.0 / 80.0
"""Seconds. A joint target ``v * DAMPING_OVER_STIFFNESS`` ahead of the arm keeps it moving at ``v``."""
EXTRA_DAMPING = 0.075
"""Seconds. Adds ``80 * 0.075 = 6`` to the joints' damping of 10; with the arm stretched out, 10 alone overshoots."""
INTEGRAL_GAIN = 1.0
"""1/s."""
INTEGRAL_ZONE = 0.02
"""The integral grows only while the error is smaller than this (m), so it does not wind up on the way."""
MAX_INTEGRAL = 0.04
"""Limit of the integral term (m)."""
ARRIVAL_SPEED = 0.04
"""The hand has arrived when it is within the tolerance and slower than this (m/s)."""
MAX_STEP = 0.08
"""Largest Cartesian step per action (m)."""
MAX_ROT_STEP = 0.08
"""Largest rotation step per action (rad), as in the course's experts."""
DLS_LAMBDA = 0.01


@dataclass(frozen=True)
class Phase:
    """One phase of an expert."""

    name: str
    path: Callable[[object], torch.Tensor]
    """``env -> (N, K, 3)`` way points of the hand in world coordinates; the last one is the goal.
    Evaluated once for each environment, when it enters the phase."""
    grip: float = OPEN
    speed: float = 0.18
    """Mean speed along the path (m/s); the peak of the minimum-jerk profile is 1.875 times higher."""
    min_steps: int = 12
    hold: int = 0
    """Steps to stay at the goal after arriving, e.g. while the fingers close."""
    tolerance: float = 0.008
    settle_steps: int = 60
    """Steps allowed for arriving after the planned duration; then the phase ends anyway."""
    corner_radius: float = 0.05
    """How far before and after a way point the path may round the corner (m)."""


class PhasedStateMachine(StateMachineBase):
    """Base class: subclasses return their phases from :meth:`plan` and judge success in :meth:`success_mask`."""

    MAX_STEPS: int = 1200
    YAW_JITTER = 0.15
    """The gripper's yaw is the start yaw plus a uniform offset of at most this (rad), as in the course's experts."""

    def __init__(self) -> None:
        self.phases = self.plan()
        self._ee_idx = -1
        self._arm_ids: list[int] = []
        self._fresh = True
        self._done_all = False
        self._steps = 0
        self.timeouts: list[list[str]] = []
        """Per environment: the phases that ended without arriving (kept until the next reset)."""

    # ---- For subclasses ------------------------------------------------------

    def plan(self) -> list[Phase]:
        raise NotImplementedError

    def success_mask(self, env) -> torch.Tensor:
        raise NotImplementedError

    def on_episode_start(self, env) -> None:
        """Called on the first action of an episode, after the objects have been placed."""

    def on_phase_start(self, env, phase: int, mask: torch.Tensor) -> None:
        """Called when the environments of ``mask`` enter ``phase``, before its path is computed."""

    def yaw_offset(self, env) -> torch.Tensor:
        """(N,) yaw offset (rad) of the gripper for this episode."""
        return torch.empty(env.num_envs, device=env.device).uniform_(-self.YAW_JITTER, self.YAW_JITTER)

    # ---- StateMachineBase ------------------------------------------------------

    def setup(self, env) -> None:
        robot = env.scene["robot"]
        ids, _ = robot.find_bodies(EE_BODY)
        if not ids:
            raise ValueError(f"The robot has no body '{EE_BODY}'")
        self._ee_idx = int(ids[0])
        names = list(robot.data.joint_names)
        self._arm_ids = [names.index(name) for name in ARM_JOINTS]
        if not robot.is_fixed_base:
            raise ValueError("PhasedStateMachine expects a robot with a fixed base")
        rest = torch.zeros(env.num_envs, len(names), device=env.device)
        for i, name in enumerate(names):
            rest[:, i] = REST_JOINT_POS.get(name, 0.0)
        robot.write_joint_state_to_sim(position=rest, velocity=torch.zeros_like(rest))
        env.sim.step(render=False)
        env.scene.update(dt=env.physics_dt)

    def check_success(self, env) -> bool:
        return bool(self.success_mask(env).all().item())

    def reset(self) -> None:
        self._fresh = True
        self._done_all = False
        self._steps = 0

    @property
    def is_episode_done(self) -> bool:
        return self._done_all

    @property
    def step_count(self) -> int:
        return self._steps

    def phase_names(self) -> list[str]:
        """The current phase of every environment (``"done"`` after the last one)."""
        return [self.phases[k].name if k < len(self.phases) else "done" for k in self._phase.tolist()]

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene["robot"]
        ee_pos, ee_quat = robot.data.body_pos_w[:, self._ee_idx], robot.data.body_quat_w[:, self._ee_idx]
        if self._fresh:
            self._begin(env, ee_pos, ee_quat)
        self._enter_phases(env)

        tau = self._t.to(ee_pos.dtype) / self._duration
        s, ds = minimum_jerk(tau)
        rows = torch.arange(env.num_envs, device=env.device)
        x = s * (PATH_SAMPLES - 1)
        lo = x.floor().long().clamp(0, PATH_SAMPLES - 2)
        w = (x - lo).unsqueeze(1)
        a, b = self._path[rows, lo], self._path[rows, lo + 1]
        setpoint = a * (1 - w) + b * w
        # Speed along the path: d(position)/ds * ds/dtau * dtau/dt.
        velocity = (b - a) * (PATH_SAMPLES - 1) * ds.unsqueeze(1) * (STEP_HZ / self._duration).unsqueeze(1)
        self.setpoint = setpoint

        measured = (ee_pos - self._last_ee) * STEP_HZ
        self._last_ee = ee_pos.clone()
        error = setpoint - ee_pos
        close = torch.linalg.norm(error, dim=1, keepdim=True) < INTEGRAL_ZONE
        self._integral = torch.where(
            close, _clamp(self._integral + INTEGRAL_GAIN / STEP_HZ * error, MAX_INTEGRAL), self._integral
        )
        step = error + self._integral + velocity * DAMPING_OVER_STIFFNESS + (velocity - measured) * EXTRA_DAMPING
        action = self._joint_targets(env, robot, step, ee_quat)

        goal = self._path[:, -1]
        distance = torch.linalg.norm(goal - ee_pos, dim=1)
        planned = self._t >= self._duration
        arrived = planned & (distance < self._tolerance) & (torch.linalg.norm(measured, dim=1) < ARRIVAL_SPEED)
        self._hold_count = torch.where(arrived | (self._hold_count > 0), self._hold_count + 1, self._hold_count)
        late = planned & (self._t >= self._duration + self._settle) & (self._hold_count == 0)
        for i in torch.nonzero(late & (self._phase < len(self.phases))).flatten().tolist():
            self.timeouts[i].append(self.phases[int(self._phase[i])].name)
        self._finished = (self._hold_count > self._hold) | late
        return torch.cat([action, self._grip.unsqueeze(1)], dim=1)

    def advance(self) -> None:
        if self._done_all:
            return
        self._steps += 1
        self._t += 1
        move_on = self._finished & (self._phase < len(self.phases))
        self._phase = torch.where(move_on, self._phase + 1, self._phase)
        self._enter = move_on
        if bool((self._phase >= len(self.phases)).all()) or self._steps >= self.MAX_STEPS:
            self._done_all = True

    # ---- Internals --------------------------------------------------------------

    def _begin(self, env, ee_pos: torch.Tensor, ee_quat: torch.Tensor) -> None:
        n, device, dtype = env.num_envs, env.device, ee_pos.dtype
        self._fresh = False
        self._phase = torch.zeros(n, dtype=torch.long, device=device)
        self._t = torch.zeros(n, dtype=torch.long, device=device)
        self._enter = torch.ones(n, dtype=torch.bool, device=device)
        self._finished = torch.zeros(n, dtype=torch.bool, device=device)
        self._hold_count = torch.zeros(n, dtype=torch.long, device=device)
        self._hold = torch.zeros(n, dtype=torch.long, device=device)
        self._settle = torch.zeros(n, dtype=torch.long, device=device)
        self._tolerance = torch.zeros(n, dtype=dtype, device=device)
        self._duration = torch.ones(n, dtype=dtype, device=device)
        self._grip = torch.full((n,), OPEN, dtype=dtype, device=device)
        self._path = ee_pos.clone().unsqueeze(1).repeat(1, PATH_SAMPLES, 1)
        self._integral = torch.zeros_like(ee_pos)
        self._last_ee = ee_pos.clone()
        self.start_ee_pos = ee_pos.clone()
        self.timeouts = [[] for _ in range(n)]
        self._yaw = self._heading(ee_quat) + self.yaw_offset(env).to(dtype)
        self.on_episode_start(env)

    def _enter_phases(self, env) -> None:
        """Plan the path of every environment that has just entered a phase."""
        if not bool(self._enter.any()):
            return
        for k, phase in enumerate(self.phases):
            mask = self._enter & (self._phase == k)
            if not bool(mask.any()):
                continue
            self.on_phase_start(env, k, mask)
            way_points = phase.path(env)
            if way_points.dim() == 2:
                way_points = way_points.unsqueeze(1)
            for i in torch.nonzero(mask).flatten().tolist():
                # Start from the last setpoint, not from the measured pose: no jump in the target.
                points = torch.cat([self._path[i, -1:], way_points[i].to(self._path.dtype)])
                self._path[i], length = resample(round_corners(points, phase.corner_radius))
                self._duration[i] = max(phase.min_steps, math.ceil(length / phase.speed * STEP_HZ), 1)
                self._grip[i] = phase.grip
                self._hold[i] = phase.hold
                self._settle[i] = phase.settle_steps
                self._tolerance[i] = phase.tolerance
            self._t = torch.where(mask, torch.zeros_like(self._t), self._t)
            self._hold_count = torch.where(mask, torch.zeros_like(self._hold_count), self._hold_count)
        self._enter = torch.zeros_like(self._enter)

    def _joint_targets(self, env, robot, step_w: torch.Tensor, ee_quat: torch.Tensor) -> torch.Tensor:
        """Joint position targets for a Cartesian step (damped least squares, in the robot's root frame)."""
        root_inv = quat_inv(robot.data.root_quat_w)
        n = env.num_envs
        roll = torch.full((n,), math.pi, device=env.device, dtype=ee_quat.dtype)
        target_quat = quat_from_euler_xyz(roll, torch.zeros_like(roll), self._yaw)
        error = quat_mul(target_quat, quat_inv(ee_quat))
        error = torch.where(error[:, :1] < 0.0, -error, error)
        delta = torch.cat(
            [
                _clamp(quat_apply(root_inv, step_w), MAX_STEP),
                _clamp(quat_apply(root_inv, axis_angle_from_quat(error)), MAX_ROT_STEP),
            ],
            dim=1,
        )
        jacobian = robot.root_physx_view.get_jacobians()[:, self._ee_idx - 1, :, self._arm_ids].clone()
        rotation = matrix_from_quat(root_inv)
        jacobian[:, :3] = torch.bmm(rotation, jacobian[:, :3])
        jacobian[:, 3:] = torch.bmm(rotation, jacobian[:, 3:])
        jt = jacobian.transpose(1, 2)
        damping = DLS_LAMBDA**2 * torch.eye(6, device=env.device, dtype=jacobian.dtype)
        dq = (jt @ torch.inverse(jacobian @ jt + damping) @ delta.unsqueeze(-1)).squeeze(-1)
        target = robot.data.joint_pos[:, self._arm_ids] + dq
        limits = robot.data.soft_joint_pos_limits[:, self._arm_ids]
        return torch.clamp(target, limits[..., 0], limits[..., 1])

    @staticmethod
    def _heading(quat: torch.Tensor) -> torch.Tensor:
        """Yaw of the hand's x axis in the world."""
        x_axis = torch.zeros(quat.shape[0], 3, device=quat.device, dtype=quat.dtype)
        x_axis[:, 0] = 1.0
        x_axis = quat_apply(quat, x_axis)
        return torch.atan2(x_axis[:, 1], x_axis[:, 0])


def _clamp(delta: torch.Tensor, limit: float) -> torch.Tensor:
    norm = torch.linalg.norm(delta, dim=-1, keepdim=True).clamp_min(1e-9)
    return delta * torch.clamp(limit / norm, max=1.0)
