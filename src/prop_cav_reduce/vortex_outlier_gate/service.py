"""Outlier quarantine, long-tail preservation, and versioned commit gating."""

import math
from typing import Sequence

from prop_cav_reduce.blade_shard_sum.contracts import NormalEquationSolution
from prop_cav_reduce.cavitation_norm.contracts import NormalizedSample

from .contracts import (
    GateDecision,
    GatePolicy,
    QuarantinedSample,
)


def _predict_value(solution: NormalEquationSolution, features: Sequence[float]) -> float:
    return solution.intercept + math.fsum(w * x for w, x in zip(solution.coefficients, features))


def _compute_robust_scale(residuals: Sequence[float], floor: float = 1e-3) -> float:
    if not residuals:
        return floor
    ordered = sorted(residuals)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        median = ordered[mid]
    else:
        median = 0.5 * (ordered[mid - 1] + ordered[mid])
    abs_devs = sorted(abs(r - median) for r in ordered)
    mad = abs_devs[len(abs_devs) // 2]
    return max(1.4826 * mad, floor)


def evaluate_vortex_gate(
    batch_id: str,
    samples: Sequence[NormalizedSample],
    solution: NormalEquationSolution,
    parity_diff: float,
    policy: GatePolicy,
    active_policy_version: str,
) -> GateDecision:
    """Classify valid samples into nominal, downweighted cavitation tail, or quarantined spike."""
    if (
        policy.is_frozen
        or policy.policy_version != active_policy_version
        or solution.policy_version != active_policy_version
    ):
        return GateDecision(
            batch_id=batch_id,
            policy_version=policy.policy_version,
            revision=policy.revision,
            verdict="FREEZE_STALE",
            parity_diff=parity_diff,
            kept_count=0,
            tail_downweighted_count=0,
            quarantined=(),
            effective_weights={},
            reason="stale_or_frozen_policy_version",
            allow_commit=False,
        )

    if not math.isfinite(parity_diff) or parity_diff > policy.max_parity_drift:
        return GateDecision(
            batch_id=batch_id,
            policy_version=policy.policy_version,
            revision=policy.revision,
            verdict="REJECT_PARITY",
            parity_diff=parity_diff,
            kept_count=0,
            tail_downweighted_count=0,
            quarantined=(),
            effective_weights={},
            reason="parity_drift_exceeded",
            allow_commit=False,
        )

    valid_samples = [
        item
        for item in samples
        if item.valid_mask == 1 and item.weight > 0.0
    ]
    if not valid_samples:
        return GateDecision(
            batch_id=batch_id,
            policy_version=policy.policy_version,
            revision=policy.revision,
            verdict="ACCEPT",
            parity_diff=parity_diff,
            kept_count=0,
            tail_downweighted_count=0,
            quarantined=(),
            effective_weights={},
            reason="empty_or_padding_only_batch",
            allow_commit=True,
        )

    for item in valid_samples:
        if item.policy_version != active_policy_version:
            return GateDecision(
                batch_id=batch_id,
                policy_version=policy.policy_version,
                revision=policy.revision,
                verdict="FREEZE_STALE",
                parity_diff=parity_diff,
                kept_count=0,
                tail_downweighted_count=0,
                quarantined=(),
                effective_weights={},
                reason="sample_policy_version_mismatch",
                allow_commit=False,
            )

    raw_residuals = [
        abs(_predict_value(solution, item.features) - item.target_kt)
        for item in valid_samples
    ]
    scale = max(_compute_robust_scale(raw_residuals), solution.residual_rms * 0.5, 1e-3)

    quarantined: list[QuarantinedSample] = []
    weights: dict[str, float] = {}
    tail_count = 0
    kept_count = 0

    for item, res in zip(valid_samples, raw_residuals):
        z_score = res / scale
        extreme_acoustic = item.acoustic_db >= policy.acoustic_spike_db + 12.0
        combined_spike = (
            item.acoustic_db >= policy.acoustic_spike_db
            and z_score >= policy.residual_z_quarantine
        )
        extreme_residual = z_score >= policy.residual_z_quarantine * 1.6

        if extreme_acoustic or combined_spike or extreme_residual:
            reason = (
                "tip_vortex_acoustic_spike"
                if item.acoustic_db >= policy.acoustic_spike_db
                else "extreme_hydrodynamic_residual"
            )
            quarantined.append(
                QuarantinedSample(
                    sample_id=item.sample_id,
                    run_id=item.run_id,
                    acoustic_db=item.acoustic_db,
                    residual=res,
                    reason=reason,
                )
            )
            weights[item.sample_id] = 0.0
            continue

        is_low_sigma_tail = (
            item.cavitation_number <= policy.tail_cavitation_sigma
            and item.acoustic_db < policy.acoustic_spike_db
        )
        if is_low_sigma_tail:
            weights[item.sample_id] = policy.tail_downweight
            tail_count += 1
        else:
            weights[item.sample_id] = 1.0
        kept_count += 1

    quarantine_ratio = len(quarantined) / len(valid_samples)
    if len(valid_samples) >= 4 and quarantine_ratio > policy.max_quarantine_ratio:
        return GateDecision(
            batch_id=batch_id,
            policy_version=policy.policy_version,
            revision=policy.revision,
            verdict="REJECT_EXCESS_SPIKES",
            parity_diff=parity_diff,
            kept_count=kept_count,
            tail_downweighted_count=tail_count,
            quarantined=tuple(quarantined),
            effective_weights=weights,
            reason="quarantine_ratio_exceeded",
            allow_commit=False,
        )

    if quarantined:
        verdict = "QUARANTINE_PARTIAL"
        reason = "tip_vortex_spikes_isolated"
    elif tail_count > 0:
        verdict = "DOWNWEIGHT_TAIL"
        reason = "low_sigma_cavitation_tail_preserved"
    else:
        verdict = "ACCEPT"
        reason = "nominal_tunnel_batch"

    return GateDecision(
        batch_id=batch_id,
        policy_version=policy.policy_version,
        revision=policy.revision,
        verdict=verdict,
        parity_diff=parity_diff,
        kept_count=kept_count,
        tail_downweighted_count=tail_count,
        quarantined=tuple(quarantined),
        effective_weights=weights,
        reason=reason,
        allow_commit=True,
    )


def apply_gate_weights(
    samples: Sequence[NormalizedSample],
    decision: GateDecision,
) -> tuple[NormalizedSample, ...]:
    """Return samples updated with gate-assigned weights and quarantine masks."""
    updated: list[NormalizedSample] = []
    for item in samples:
        if item.valid_mask == 0:
            updated.append(item)
            continue
        new_weight = decision.effective_weights.get(item.sample_id, item.weight)
        if new_weight <= 0.0:
            updated.append(
                NormalizedSample(
                    sample_id=item.sample_id,
                    run_id=item.run_id,
                    blade_seq=item.blade_seq,
                    tap_id=item.tap_id,
                    policy_version=item.policy_version,
                    canonical_key=item.canonical_key,
                    features=(0.0,) * len(item.features),
                    raw_poly=(0.0,) * len(item.raw_poly),
                    target_kt=0.0,
                    target_kq=0.0,
                    cavitation_number=0.0,
                    acoustic_db=item.acoustic_db,
                    valid_mask=0,
                    weight=0.0,
                    isolation_reason="vortex_quarantined",
                )
            )
        else:
            updated.append(
                NormalizedSample(
                    sample_id=item.sample_id,
                    run_id=item.run_id,
                    blade_seq=item.blade_seq,
                    tap_id=item.tap_id,
                    policy_version=item.policy_version,
                    canonical_key=item.canonical_key,
                    features=item.features,
                    raw_poly=item.raw_poly,
                    target_kt=item.target_kt,
                    target_kq=item.target_kq,
                    cavitation_number=item.cavitation_number,
                    acoustic_db=item.acoustic_db,
                    valid_mask=1,
                    weight=new_weight,
                    isolation_reason=item.isolation_reason,
                )
            )
    return tuple(updated)
