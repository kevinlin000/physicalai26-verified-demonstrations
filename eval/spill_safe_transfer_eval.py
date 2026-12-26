"""Main evaluation of the spill-safe transfer task: a laptop stands on the straight way from mug to coaster in every episode.

    python scripts/rollout.py --task eval/spill_safe_transfer_eval.py --policy_type lerobot-act \\
        --policy_checkpoint_path <.../pretrained_model> --seed 42 --eval_rounds 100 --num_envs 1 ...

An episode is a success when the mug stands on the coaster, let go, upright and at rest, and during the whole
episode it was never above the laptop, was not tilted enough to spill, and the laptop was not pushed (``mdp.py``).
Time limit 25 s; the expert needs 12 to 16 s. Every start lies inside the recording ranges.

The other evaluation files import this one and change only what stands between mug and coaster. Episode k has
the same mug, coaster and light in all of them, and whatever lies in the way lies at the same place.
"""

import gymnasium as gym
from isaaclab.utils import configclass
from isaaclab.utils.seed import configure_seed

from simulator.tasks.spill_safe_transfer.spill_safe_transfer_env_cfg import SpillSafeTransferEnvCfg

configure_seed(42)


@configclass
class SpillSafeTransferEvalEnvCfg(SpillSafeTransferEnvCfg):
    mug_start: dict[str, tuple[float, float]] = {"x": (0.42, 0.58), "y": (0.28, 0.36), "yaw": (-0.35, 0.35)}
    coaster_start: dict[str, tuple[float, float]] = {"x": (0.42, 0.58), "y": (-0.36, -0.28)}
    item_start: dict[str, tuple[float, float]] = {"offset": (-0.045, 0.045), "y": (-0.03, 0.03), "yaw": (-0.15, 0.15)}
    light_intensity: tuple[float, float] = (2500.0, 8000.0)
    light_temperature: tuple[float, float] = (3000.0, 6500.0)


TASK_ID = "HCIS-SpillSafeTransfer-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:SpillSafeTransferEvalEnvCfg"},
)
