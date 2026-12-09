"""Deterministic hydrodynamic gradient accumulation, clipping, and decay."""

import math
from typing import Sequence

from prop_cav_reduce.cavitation_norm.contracts import NormalizedSample
from prop_cav_reduce.hydro_ckpt_wal.contracts import StalePolicyError

from .contracts import (
    AccumScheduleConfig,
    AccumStepResult,
    GradAccumulatorState,
)


def create_accumulator_state(
    policy_version: str,
    revision: int,
    feature_dim: int = 7,
    weights: Sequence[float] | None = None,
    bias: float = 0.0,
    step_index: int = 0,
) -> GradAccumulatorState:
    """Initialize a zero-gradient accumulator state bound to a policy revision."""
    init_w = tuple(float(v) for v in weights) if weights is not None else (0.0,) * feature_dim
    if len(init_w) != feature_dim:
        raise ValueError(f"expected {feature_dim} weights, got {len(init_w)}")
    return GradAccumulatorState(
        policy_version=policy_version,
        revision=revision,
        step_index=step_index,
        weights=init_w,
        bias=float(bias),
        accum_grad_w=(0.0,) * feature_dim,
        accum_grad_b=0.0,
        valid_samples=0,
        padding_skipped=0,
        last_update_norm=0.0,
        effective_lr=0.0,
    )


def scheduled_lr(config: AccumScheduleConfig, step_index: int) -> float:
    """Compute exponential step-decayed learning rate bounded below by min_lr."""
    return max(config.min_lr, config.base_lr * (config.decay_rate ** max(0, step_index)))


def _assert_active_policy(state: GradAccumulatorState, config: AccumScheduleConfig) -> None:
    if config.is_frozen:
        raise StalePolicyError(f"accumulator policy {config.policy_version} is frozen")
    if state.policy_version != config.policy_version:
        raise StalePolicyError(
            f"state policy {state.policy_version} != active policy {config.policy_version}"
        )


def accumulate_micro_batch_gradients(
    state: GradAccumulatorState,
    samples: Sequence[NormalizedSample],
    config: AccumScheduleConfig,
) -> GradAccumulatorState:
    """Accumulate unnormalized sample gradients over valid non-padding samples."""
    _assert_active_policy(state, config)

    dim = len(state.weights)
    valid = [
        item
        for item in samples
        if item.valid_mask == 1 and item.weight > 0.0
    ]
    skipped = len(samples) - len(valid)
    if not valid:
        return GradAccumulatorState(
            policy_version=state.policy_version,
            revision=state.revision,
            step_index=state.step_index,
            weights=state.weights,
            bias=state.bias,
            accum_grad_w=state.accum_grad_w,
            accum_grad_b=state.accum_grad_b,
            valid_samples=state.valid_samples,
            padding_skipped=state.padding_skipped + skipped,
            last_update_norm=state.last_update_norm,
            effective_lr=state.effective_lr,
        )

    for item in valid:
        if item.policy_version != config.policy_version:
            raise StalePolicyError(
                f"sample {item.sample_id} policy {item.policy_version} != {config.policy_version}"
            )

    valid.sort(key=lambda s: s.canonical_key)
    grad_w_terms: list[list[float]] = [[] for _ in range(dim)]
    grad_b_terms: list[float] = []

    for item in valid:
        pred = state.bias + math.fsum(w * x for w, x in zip(state.weights, item.features))
        err = (pred - item.target_kt) * item.weight
        grad_b_terms.append(err)
        for j in range(dim):
            grad_w_terms[j].append(err * item.features[j])

    next_grad_w = tuple(
        math.fsum((state.accum_grad_w[j], *grad_w_terms[j]))
        for j in range(dim)
    )
    next_grad_b = math.fsum((state.accum_grad_b, *grad_b_terms))

    return GradAccumulatorState(
        policy_version=state.policy_version,
        revision=state.revision,
        step_index=state.step_index,
        weights=state.weights,
        bias=state.bias,
        accum_grad_w=next_grad_w,
        accum_grad_b=next_grad_b,
        valid_samples=state.valid_samples + len(valid),
        padding_skipped=state.padding_skipped + skipped,
        last_update_norm=state.last_update_norm,
        effective_lr=state.effective_lr,
    )


def merge_accumulator_states(
    states: Sequence[GradAccumulatorState],
    config: AccumScheduleConfig,
) -> GradAccumulatorState:
    """Merge partial gradient accumulators produced across independent shards."""
    if config.is_frozen:
        raise StalePolicyError(f"accumulator policy {config.policy_version} is frozen")
    if not states:
        raise ValueError("states must be non-empty")

    base = states[0]
    _assert_active_policy(base, config)
    dim = len(base.weights)

    merged_w = []
    for j in range(dim):
        merged_w.append(math.fsum(st.accum_grad_w[j] for st in states))
    merged_b = math.fsum(st.accum_grad_b for st in states)
    total_valid = sum(st.valid_samples for st in states)
    total_skipped = sum(st.padding_skipped for st in states)

    for st in states[1:]:
        _assert_active_policy(st, config)
        if st.weights != base.weights or st.bias != base.bias:
            raise ValueError("all shard accumulators must share identical base weights")

    return GradAccumulatorState(
        policy_version=base.policy_version,
        revision=base.revision,
        step_index=base.step_index,
        weights=base.weights,
        bias=base.bias,
        accum_grad_w=tuple(merged_w),
        accum_grad_b=merged_b,
        valid_samples=total_valid,
        padding_skipped=total_skipped,
        last_update_norm=base.last_update_norm,
        effective_lr=base.effective_lr,
    )


def apply_accumulated_step(
    state: GradAccumulatorState,
    config: AccumScheduleConfig,
) -> AccumStepResult:
    """Normalize accumulated gradients, apply L2 clipping, and update weights."""
    _assert_active_policy(state, config)

    dim = len(state.weights)
    lr = scheduled_lr(config, state.step_index)
    if state.valid_samples <= 0:
        reset_state = GradAccumulatorState(
            policy_version=state.policy_version,
            revision=state.revision,
            step_index=state.step_index,
            weights=state.weights,
            bias=state.bias,
            accum_grad_w=(0.0,) * dim,
            accum_grad_b=0.0,
            valid_samples=0,
            padding_skipped=state.padding_skipped,
            last_update_norm=0.0,
            effective_lr=lr,
        )
        return AccumStepResult(
            state=reset_state,
            batch_grad_norm=0.0,
            clipped=False,
            applied=False,
            reason="zero_valid_samples",
        )

    inv_n = 1.0 / float(state.valid_samples)
    grad_w = [
        state.accum_grad_w[j] * inv_n + config.ridge_lambda * state.weights[j]
        for j in range(dim)
    ]
    grad_b = state.accum_grad_b * inv_n

    sq_sum = math.fsum([g * g for g in grad_w] + [grad_b * grad_b])
    grad_norm = math.sqrt(sq_sum)
    clipped = False
    if grad_norm > config.clip_norm and grad_norm > 0.0:
        scale = config.clip_norm / grad_norm
        grad_w = [g * scale for g in grad_w]
        grad_b *= scale
        clipped = True
        update_norm = config.clip_norm
    else:
        update_norm = grad_norm

    new_weights = tuple(state.weights[j] - lr * grad_w[j] for j in range(dim))
    new_bias = state.bias - lr * grad_b

    next_state = GradAccumulatorState(
        policy_version=state.policy_version,
        revision=state.revision,
        step_index=state.step_index + 1,
        weights=new_weights,
        bias=new_bias,
        accum_grad_w=(0.0,) * dim,
        accum_grad_b=0.0,
        valid_samples=0,
        padding_skipped=0,
        last_update_norm=update_norm,
        effective_lr=lr,
    )
    return AccumStepResult(
        state=next_state,
        batch_grad_norm=grad_norm,
        clipped=clipped,
        applied=True,
        reason="applied",
    )
