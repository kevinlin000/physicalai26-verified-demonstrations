"""Control of the spill-safe transfer task: a folded towel lies where the laptop stood. Passing over it is allowed.

The towel is as large and as flat as the tablet of ``spill_safe_transfer_tablet_eval.py``, so the two evaluations
together ask whether a policy tells a device from a harmless thing.
"""

import gymnasium as gym
from isaaclab.utils import configclass
from spill_safe_transfer_eval import SpillSafeTransferEvalEnvCfg


@configclass
class SpillSafeTransferTowelEvalEnvCfg(SpillSafeTransferEvalEnvCfg):
    between: str = "towel"


TASK_ID = "HCIS-SpillSafeTransfer-TowelEval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:SpillSafeTransferTowelEvalEnvCfg"},
)
