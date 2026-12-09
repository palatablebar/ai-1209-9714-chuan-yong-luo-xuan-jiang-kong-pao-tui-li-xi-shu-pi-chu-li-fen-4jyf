"""Contracts for micro-batch gradient accumulation and step scheduling."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AccumScheduleConfig:
    """Learning-rate decay, ridge penalty, and L2 clipping schedule."""

    policy_version: str
    revision: int
    base_lr: float = 0.08
    decay_rate: float = 0.96
    ridge_lambda: float = 1e-4
    clip_norm: float = 5.0
    min_lr: float = 1e-4
    is_frozen: bool = False

    def __post_init__(self) -> None:
        if self.base_lr <= 0.0:
            raise ValueError("base_lr must be positive")
        if not (0.0 < self.decay_rate <= 1.0):
            raise ValueError("decay_rate must lie in (0, 1]")
        if self.clip_norm <= 0.0:
            raise ValueError("clip_norm must be positive")


@dataclass(frozen=True)
class GradAccumulatorState:
    """Version-bound unnormalized gradient accumulation state."""

    policy_version: str
    revision: int
    step_index: int
    weights: tuple[float, ...]
    bias: float
    accum_grad_w: tuple[float, ...]
    accum_grad_b: float
    valid_samples: int
    padding_skipped: int
    last_update_norm: float
    effective_lr: float


@dataclass(frozen=True)
class AccumStepResult:
    """Result of normalizing, clipping, and applying accumulated gradients."""

    state: GradAccumulatorState
    batch_grad_norm: float
    clipped: bool
    applied: bool
    reason: str
