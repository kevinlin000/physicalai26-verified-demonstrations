import gymnasium as gym

CONFIGURATIONS = {
    "HCIS-SpillSafeTransfer-SingleArm-v0": "SpillSafeTransferEnvCfg",
    "HCIS-SpillSafeTransfer-Free-SingleArm-v0": "SpillSafeTransferFreeEnvCfg",
    "HCIS-SpillSafeTransfer-Aside-SingleArm-v0": "SpillSafeTransferAsideEnvCfg",
    "HCIS-SpillSafeTransfer-Towel-SingleArm-v0": "SpillSafeTransferTowelEnvCfg",
    "HCIS-SpillSafeTransfer-Keyboard-SingleArm-v0": "SpillSafeTransferKeyboardEnvCfg",
    "HCIS-SpillSafeTransfer-Tablet-SingleArm-v0": "SpillSafeTransferTabletEnvCfg",
}
"""Task id -> configuration: the same task with different things on the desk. The experts read this list too (``datagen/registry.py``)."""

for _task_id, _config in CONFIGURATIONS.items():
    gym.register(
        id=_task_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}.spill_safe_transfer_env_cfg:{_config}"},
    )
