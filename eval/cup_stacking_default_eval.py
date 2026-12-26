"""The cup stacking evaluation in the ranges of the task's own configuration, in which ``cup_v0`` was recorded.

``cup_stacking_eval.py`` starts the cups in areas of 20 x 20 cm and varies the light and the wording; the task configuration has a
quarter of that area for the blue cup, nearly one light and nearly one wording. This file shows whether a policy trained on ``cup_v0``
works where its demonstrations are. It imports the provided evaluation and does not change it: same scene, same success criterion, same
time limit. The numbers are those of ``cup_stacking_env_cfg.py`` (a test compares them).
"""

import gymnasium as gym
from cup_stacking_eval import CupStackingEvalEnvCfg
from isaaclab.utils import configclass


@configclass
class CupStackingDefaultEvalEnvCfg(CupStackingEvalEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.blue_cup.init_state.pos = (8.95, 6.52, 1.0)
        self.scene.pink_cup.init_state.pos = (9.07, 6.43, 1.0)
        self.events.domain_randomize_0.params.update(
            pose_ranges={
                "blue_cup": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (0.0, 0.0)},
                "pink_cup": {"x": (0.02, 0.05), "y": (0.02, 0.05), "z": (0.0, 0.0)},
            }
        )
        self.events.domain_randomize_1.params.update(intensity_range=(4500.0, 5500.0), color_temperature_range=(5300.0, 5900.0))
        self.events.domain_randomize_2.params.update(weights={"name": 0.99, "color": 0.01})


TASK_ID = "Project-CupStacking-DefaultEval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:CupStackingDefaultEvalEnvCfg"},
)
