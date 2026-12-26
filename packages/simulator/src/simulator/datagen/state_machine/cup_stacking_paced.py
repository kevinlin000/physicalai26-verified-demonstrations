"""Cup stacking without a timetable: the course's plan on ``PhasedStateMachine`` (project extension).

Same plan as ``CupStackingStateMachine`` (hover, descend, close, lift, move above
the pink cup, lower, open, retreat), with two differences:

- a phase ends when the hand has arrived, so cups that are far apart no longer
  run out of time;
- the hand's offset to the blue cup is measured once the fingers are closed and used when the
  cup is placed, so a grasp that is a little off centre does not become a stack
  that is off centre.

An episode counts as a success only under the rule of ``eval/cup_stacking_eval.py``.
"""

from __future__ import annotations

import torch

from .phased import CLOSE, OPEN, Phase, PhasedStateMachine

BLUE, PINK = "blue_cup", "pink_cup"

HOVER = 0.15
GRASP = 0.075
"""Hand height above the cup's root (its rim) while grasping: the fingertips are 2.8 cm below the rim."""
CLEAR = 0.14
"""Height of the blue cup's root above the pink cup's root while it travels; stacked it is about 0.094."""
RELEASE = 0.097

EVAL_XY_TOLERANCE = 0.02
EVAL_Z_RANGE = (0.08, 0.10)


def stacked(env) -> torch.Tensor:
    """(N,) bool: the success rule of the evaluation file."""
    offset = env.scene[BLUE].data.root_pos_w - env.scene[PINK].data.root_pos_w
    ok = torch.all(torch.abs(offset[:, :2]) <= EVAL_XY_TOLERANCE, dim=1)
    return ok & (offset[:, 2] >= EVAL_Z_RANGE[0]) & (offset[:, 2] <= EVAL_Z_RANGE[1])


class PacedCupStackingStateMachine(PhasedStateMachine):
    """Scripted expert for ``HCIS-CupStacking-SingleArm-v0`` and its variants."""

    def plan(self) -> list[Phase]:
        return [
            Phase("hover", lambda env: self._above(env, BLUE, HOVER), OPEN, speed=0.20, tolerance=0.02),
            Phase("descend", lambda env: self._above(env, BLUE, GRASP), OPEN, speed=0.12, tolerance=0.005, hold=4),
            Phase("close", lambda env: self._above(env, BLUE, GRASP), CLOSE, min_steps=1, hold=20),
            Phase("lift", lambda env: self._lifted(env), CLOSE, speed=0.15, tolerance=0.02),
            Phase("carry", lambda env: self._cup_at(env, CLEAR), CLOSE, speed=0.15, tolerance=0.006, hold=4),
            Phase("lower", lambda env: self._cup_at(env, RELEASE), CLOSE, speed=0.06, tolerance=0.004, hold=6),
            Phase("open", lambda env: self._cup_at(env, RELEASE), OPEN, min_steps=1, hold=15),
            Phase("retreat", lambda env: self._retreat(env), OPEN, speed=0.15, tolerance=0.02, hold=10),
        ]

    def success_mask(self, env) -> torch.Tensor:
        return stacked(env)

    def on_phase_start(self, env, phase: int, mask: torch.Tensor) -> None:
        name = self.phases[phase].name
        hand = env.scene["robot"].data.body_pos_w[:, self._ee_idx]
        blue = env.scene[BLUE].data.root_pos_w
        if not hasattr(self, "_grasp_offset") or self._grasp_offset.shape != hand.shape:
            self._grasp_offset = torch.zeros_like(hand)
        if name == "lift":  # where the hand holds the cup, while the cup still stands on the counter
            self._grasp_offset[mask] = (hand - blue)[mask]

    # ---- Goals (world coordinates of the hand) --------------------------------------

    def _above(self, env, name: str, height: float) -> torch.Tensor:
        goal = env.scene[name].data.root_pos_w.clone()
        goal[:, 2] += height
        return goal

    def _lifted(self, env) -> torch.Tensor:
        goal = self._path[:, -1].clone()
        goal[:, 2] = env.scene[PINK].data.root_pos_w[:, 2] + CLEAR + GRASP
        return goal

    def _cup_at(self, env, height: float) -> torch.Tensor:
        """Hand position that puts the blue cup's root ``height`` above the pink cup's root."""
        goal = env.scene[PINK].data.root_pos_w + self._grasp_offset
        goal[:, 2] += height
        return goal

    def _retreat(self, env) -> torch.Tensor:
        goal = self._path[:, -1].clone()
        goal[:, 2] += 0.12
        return goal
