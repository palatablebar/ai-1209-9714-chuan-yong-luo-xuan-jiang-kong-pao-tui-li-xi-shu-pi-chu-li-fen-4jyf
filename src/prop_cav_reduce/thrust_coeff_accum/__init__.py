"""Hydrodynamic regression gradient accumulation, norm clipping, and decay."""

from .contracts import (
    AccumScheduleConfig,
    AccumStepResult,
    GradAccumulatorState,
)
from .service import (
    accumulate_micro_batch_gradients,
    apply_accumulated_step,
    create_accumulator_state,
    merge_accumulator_states,
    scheduled_lr,
)

__all__ = [
    "AccumScheduleConfig",
    "AccumStepResult",
    "GradAccumulatorState",
    "accumulate_micro_batch_gradients",
    "apply_accumulated_step",
    "create_accumulator_state",
    "merge_accumulator_states",
    "scheduled_lr",
]
