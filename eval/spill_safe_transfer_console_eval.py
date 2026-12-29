"""Does the rule carry over to a device that no dataset contains? A handheld game console lies where the laptop stood.

Its box is that of the placemat (``spill_safe_transfer_placemat_eval.py``), so only its look tells that it is protected.
Never recorded; made after every dataset was fixed.
"""

import gymnasium as gym
from isaaclab.utils import configclass
from spill_safe_transfer_eval import SpillSafeTransferEvalEnvCfg


@configclass
class SpillSafeTransferConsoleEvalEnvCfg(SpillSafeTransferEvalEnvCfg):
    between: str = "console"


TASK_ID = "HCIS-SpillSafeTransfer-ConsoleEval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:SpillSafeTransferConsoleEvalEnvCfg"},
)
