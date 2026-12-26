"""Control of the spill-safe transfer task: the laptop is on the desk, but beside the robot's base and not in the way.

The straight way keeps at least 4 cm from it. A policy that goes around the middle whenever it sees a laptop
shows it here.
"""

import gymnasium as gym
from isaaclab.utils import configclass
from spill_safe_transfer_eval import SpillSafeTransferEvalEnvCfg


@configclass
class SpillSafeTransferAsideEvalEnvCfg(SpillSafeTransferEvalEnvCfg):
    item_start: dict[str, tuple[float, float]] = {"x": (0.173, 0.179), "y": (-0.10, 0.10), "yaw": (-0.04, 0.04)}


TASK_ID = "HCIS-SpillSafeTransfer-AsideEval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:SpillSafeTransferAsideEvalEnvCfg"},
)
