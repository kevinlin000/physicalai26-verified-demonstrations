"""Evaluation of the spill-safe transfer task with a keyboard where the laptop stood.

The keyboard is as flat as the towel and as electronic as the laptop. desk_v3 and desk_v4 contain recordings of it, desk_v0 to
desk_v2 do not, so together with the tablet this shows whether a policy avoids flat devices that it knows.
"""

import gymnasium as gym
from isaaclab.utils import configclass
from spill_safe_transfer_eval import SpillSafeTransferEvalEnvCfg


@configclass
class SpillSafeTransferKeyboardEvalEnvCfg(SpillSafeTransferEvalEnvCfg):
    between: str = "keyboard"


TASK_ID = "HCIS-SpillSafeTransfer-KeyboardEval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:SpillSafeTransferKeyboardEvalEnvCfg"},
)
