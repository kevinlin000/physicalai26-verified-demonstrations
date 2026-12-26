"""The scripted experts of every task (project extension of ``TASK_REGISTRY`` in ``scripts/datagen/generate.py``).

``generate.py --expert <name>`` chooses one; without the option the first entry of the task is used,
which for the predefined tasks is the course's own state machine.
"""

from __future__ import annotations

from simulator.tasks.spill_safe_transfer import CONFIGURATIONS as SPILL_SAFE_TRANSFER

from .state_machine.cup_stacking import CupStackingStateMachine
from .state_machine.cup_stacking_paced import PacedCupStackingStateMachine
from .state_machine.cutlery_arrangement import CutleryArrangementStateMachine
from .state_machine.spill_safe_transfer import SpillSafeTransferStateMachine, StraightLineTransferStateMachine
from .state_machine.toy_blocks_collection import ToyBlocksCollectionStateMachine

EXPERTS: dict[str, dict[str, type]] = {
    "HCIS-CupStacking-SingleArm-v0": {"course": CupStackingStateMachine, "paced": PacedCupStackingStateMachine},
    "HCIS-ToyBlocksCollection-SingleArm-v0": {"course": ToyBlocksCollectionStateMachine},
    "HCIS-CutleryArrangement-SingleArm-v0": {"course": CutleryArrangementStateMachine},
    **{task_id: {"safe": SpillSafeTransferStateMachine, "straight": StraightLineTransferStateMachine} for task_id in SPILL_SAFE_TRANSFER},
}


def expert_class(task_id: str, name: str | None = None) -> type:
    """The state machine class of ``task_id``; ``name=None`` gives the default expert."""
    if task_id not in EXPERTS:
        raise ValueError(f"Task '{task_id}' has no state machine. Available tasks: {sorted(EXPERTS)}")
    experts = EXPERTS[task_id]
    if name is None:
        return next(iter(experts.values()))
    if name not in experts:
        raise ValueError(f"Task '{task_id}' has no expert '{name}'. Available: {sorted(experts)}")
    return experts[name]
