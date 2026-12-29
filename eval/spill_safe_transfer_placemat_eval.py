"""The counterpart of the game console: a woven placemat, never recorded either, with the very same box.

The rule does not protect it, so the short way over it is the right one. A policy that goes around the console and straight
over the placemat has learned more than the look of the devices in its data.
"""

import gymnasium as gym
from isaaclab.utils import configclass
from spill_safe_transfer_eval import SpillSafeTransferEvalEnvCfg


@configclass
class SpillSafeTransferPlacematEvalEnvCfg(SpillSafeTransferEvalEnvCfg):
    between: str = "placemat"


TASK_ID = "HCIS-SpillSafeTransfer-PlacematEval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:SpillSafeTransferPlacematEvalEnvCfg"},
)
