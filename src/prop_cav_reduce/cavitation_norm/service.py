"""Feature scaling, dead pressure-tap isolation, and padding zero-masking."""

import math
from typing import Sequence

from prop_cav_reduce.hydro_ckpt_wal.contracts import StalePolicyError
from prop_cav_reduce.tunnel_run_intake.contracts import TunnelSample

from .contracts import (
    DEAD_TAP_SENTINELS,
    POLY_FEATURE_NAMES,
    FeatureScaleStats,
    NormalizedBatch,
    NormalizedSample,
    NormPolicyConfig,
)


def is_dead_tap_value(
    value: float,
    sentinels: Sequence[float] = DEAD_TAP_SENTINELS,
    max_abs: float = 1e20,
) -> tuple[bool, str]:
    """Identify non-finite readings or dead pressure-tap sentinel values."""
    if not math.isfinite(value):
        return True, "non_finite"
    if abs(value) >= 1e25:
        return True, "dead_tap_sentinel"
    for sentinel in sentinels:
        if math.isfinite(sentinel) and abs(sentinel) < 1e25 and abs(value - sentinel) <= 1e-9:
            return True, "dead_tap_sentinel"
    if abs(value) > max_abs:
        return True, "out_of_range"
    return False, ""


def _safe_square(val: float) -> float:
    if abs(val) > 1e150:
        return float("inf")
    return val * val


def _safe_product(a: float, b: float) -> float:
    if a == 0.0 or b == 0.0:
        return 0.0
    if abs(a) > 1e150 and abs(b) > 1e150:
        return float("inf")
    return a * b


def extract_poly_features(
    sample: TunnelSample,
    policy: NormPolicyConfig,
) -> tuple[tuple[float, ...], str]:
    """Extract 7-D hydrodynamic polynomial features or return an isolation reason."""
    channels = (
        sample.advance_ratio,
        sample.cavitation_number,
        sample.reynolds_e6,
        sample.pitch_ratio,
        sample.kt_measured,
        sample.kq_measured,
        sample.acoustic_db,
    )
    for ch in channels:
        bad, reason = is_dead_tap_value(ch, policy.sentinel_values, policy.max_abs_feature)
        if bad:
            return (0.0,) * len(POLY_FEATURE_NAMES), reason

    if sample.reynolds_e6 <= -1.0:
        return (0.0,) * len(POLY_FEATURE_NAMES), "invalid_reynolds"

    j_val = sample.advance_ratio
    sig_val = sample.cavitation_number
    poly = (
        j_val,
        sig_val,
        _safe_square(j_val),
        _safe_square(sig_val),
        _safe_product(j_val, sig_val),
        math.log1p(sample.reynolds_e6),
        sample.pitch_ratio,
    )
    for val in poly:
        if not math.isfinite(val):
            return (0.0,) * len(POLY_FEATURE_NAMES), "non_finite"
    return poly, ""


def _shifted_column_mean_std(values: Sequence[float], min_scale_floor: float) -> tuple[float, float]:
    """Compute anchor-shifted mean and scale-normalized std immune to cancellation."""
    if not values:
        return 0.0, max(1.0, min_scale_floor)
    anchor = values[0]
    n = len(values)
    mean = anchor + math.fsum(v - anchor for v in values) / n
    max_dev = max(abs(v - mean) for v in values)
    if max_dev == 0.0:
        return mean, min_scale_floor
    norm_sq_sum = math.fsum(((v - mean) / max_dev) ** 2 for v in values)
    std = max_dev * math.sqrt(norm_sq_sum / n)
    return mean, max(std, min_scale_floor)


def compute_shifted_feature_stats(
    samples: Sequence[TunnelSample],
    policy: NormPolicyConfig,
) -> FeatureScaleStats:
    """Compute centered scale statistics strictly across valid non-padding samples."""
    dim = len(POLY_FEATURE_NAMES)
    columns: list[list[float]] = [[] for _ in range(dim)]
    sentinel_isolated = 0
    non_finite_isolated = 0
    padding_masked = 0

    ordered = sorted(
        samples,
        key=lambda s: (1 if s.is_padding else 0, s.run_id, s.blade_seq, s.tap_id, s.sample_id),
    )
    for item in ordered:
        if item.is_padding:
            padding_masked += 1
            continue
        poly, reason = extract_poly_features(item, policy)
        if reason:
            if reason == "non_finite":
                non_finite_isolated += 1
            else:
                sentinel_isolated += 1
            continue
        for idx, val in enumerate(poly):
            columns[idx].append(val)

    valid_count = len(columns[0])
    means: list[float] = []
    stds: list[float] = []
    for col in columns:
        mean, std = _shifted_column_mean_std(col, policy.min_scale_floor)
        means.append(mean)
        stds.append(std)

    return FeatureScaleStats(
        feature_names=POLY_FEATURE_NAMES,
        means=tuple(means),
        stds=tuple(stds),
        valid_count=valid_count,
        sentinel_isolated=sentinel_isolated,
        non_finite_isolated=non_finite_isolated,
        padding_masked=padding_masked,
        policy_version=policy.policy_version,
    )


def normalize_tunnel_samples(
    batch_id: str,
    samples: Sequence[TunnelSample],
    policy: NormPolicyConfig,
    stats: FeatureScaleStats | None = None,
) -> NormalizedBatch:
    """Normalize valid samples, zero-mask padding, and isolate dead tap readings."""
    if policy.is_frozen:
        raise StalePolicyError(f"normalization policy {policy.policy_version} is frozen")

    if stats is None:
        stats = compute_shifted_feature_stats(samples, policy)
    elif stats.policy_version != policy.policy_version:
        raise StalePolicyError(
            f"stats policy {stats.policy_version} mismatches active {policy.policy_version}"
        )

    dim = len(POLY_FEATURE_NAMES)
    zero_vec = (0.0,) * dim
    normalized: list[NormalizedSample] = []

    for item in samples:
        canon_key = (1 if item.is_padding else 0, item.run_id, item.blade_seq, item.tap_id, item.sample_id)
        if item.is_padding:
            normalized.append(NormalizedSample(
                item.sample_id, item.run_id, item.blade_seq, item.tap_id, policy.policy_version,
                canon_key, zero_vec, zero_vec, 0.0, 0.0, 0.0, 0.0, 0, 0.0, "padding_slot",
            ))
            continue

        poly, reason = extract_poly_features(item, policy)
        if reason:
            normalized.append(NormalizedSample(
                item.sample_id, item.run_id, item.blade_seq, item.tap_id, policy.policy_version,
                canon_key, zero_vec, zero_vec, 0.0, 0.0, 0.0, 0.0, 0, 0.0, reason,
            ))
            continue

        scaled = tuple((poly[idx] - stats.means[idx]) / stats.stds[idx] for idx in range(dim))
        normalized.append(NormalizedSample(
            item.sample_id, item.run_id, item.blade_seq, item.tap_id, policy.policy_version,
            canon_key, scaled, poly, item.kt_measured, item.kq_measured,
            item.cavitation_number, item.acoustic_db, 1, 1.0, "",
        ))

    return NormalizedBatch(
        batch_id=batch_id,
        policy_version=policy.policy_version,
        revision=policy.revision,
        samples=tuple(normalized),
        stats=stats,
        frozen_rejected=False,
    )
