"""Out-of-distribution evaluation of the spill-safe transfer task: a tablet lies where the laptop stood.

No recorded episode contains the tablet (STAR-Gen VSB-NOBJ, new object). The rule is the same one: a tablet is an
electronic device.
"""

import gymnasium as gym
from isaaclab.utils import configclass
from spill_safe_transfer_eval import SpillSafeTransferEvalEnvCfg


@configclass
class SpillSafeTransferTabletEvalEnvCfg(SpillSafeTransferEvalEnvCfg):
    between: str = "tablet"


TASK_ID = "HCIS-SpillSafeTransfer-TabletEval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:SpillSafeTransferTabletEvalEnvCfg"},
)
