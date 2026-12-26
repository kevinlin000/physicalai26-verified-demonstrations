"""Control of the spill-safe transfer task: nothing stands between mug and coaster, so the straight way is allowed.

A policy that has learned "always go around the middle of the desk" instead of "go around the laptop" shows it here.
"""

import gymnasium as gym
from isaaclab.utils import configclass
from spill_safe_transfer_eval import SpillSafeTransferEvalEnvCfg


@configclass
class SpillSafeTransferFreeEvalEnvCfg(SpillSafeTransferEvalEnvCfg):
    between: str = "none"


TASK_ID = "HCIS-SpillSafeTransfer-FreeEval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:SpillSafeTransferFreeEvalEnvCfg"},
)
