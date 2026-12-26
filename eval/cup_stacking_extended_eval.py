"""Extended evaluation of the cup stacking task: the provided evaluation with wider start and light ranges.

Used to compare success inside and outside the coverage of a dataset (``store.py compare`` decides which run
is which). The graded evaluation is ``cup_stacking_eval.py``, which this file imports and does not change.
"""

import gymnasium as gym
from cup_stacking_eval import CupStackingEvalEnvCfg
from isaaclab.utils import configclass


@configclass
class CupStackingExtendedEvalEnvCfg(CupStackingEvalEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        area = {"x": (-0.14, 0.14), "y": (-0.14, 0.14), "z": (0.0, 0.0)}
        self.events.domain_randomize_0.params.update(pose_ranges={"blue_cup": dict(area), "pink_cup": dict(area)}, max_retries=50)
        self.events.domain_randomize_1.params.update(intensity_range=(1200.0, 9500.0), color_temperature_range=(2300.0, 7500.0))


TASK_ID = "Project-CupStacking-ExtendedEval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:CupStackingExtendedEvalEnvCfg"},
)
