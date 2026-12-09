"""Contracts for cavitation tunnel feature normalization and tap isolation."""

from dataclasses import dataclass

POLY_FEATURE_NAMES: tuple[str, ...] = (
    "advance_ratio",
    "cavitation_number",
    "j_sq",
    "sigma_sq",
    "j_sigma",
    "log_reynolds",
    "pitch_ratio",
)

DEAD_TAP_SENTINELS: tuple[float, ...] = (-9999.0, -999.0, -999.9, 1e30, -1e30)


@dataclass(frozen=True)
class NormPolicyConfig:
    """Versioned normalization parameters synchronized with the WAL ledger."""

    policy_version: str
    revision: int
    min_scale_floor: float = 1e-6
    sentinel_values: tuple[float, ...] = DEAD_TAP_SENTINELS
    max_abs_feature: float = 1e20
    is_frozen: bool = False


@dataclass(frozen=True)
class FeatureScaleStats:
    """Anchor-shifted mean and scale statistics for polynomial features."""

    feature_names: tuple[str, ...]
    means: tuple[float, ...]
    stds: tuple[float, ...]
    valid_count: int
    sentinel_isolated: int
    non_finite_isolated: int
    padding_masked: int
    policy_version: str


@dataclass(frozen=True)
class NormalizedSample:
    """Normalized or zero-masked cavitation sample bound to a policy version."""

    sample_id: str
    run_id: str
    blade_seq: int
    tap_id: str
    policy_version: str
    canonical_key: tuple[int, str, int, str, str]
    features: tuple[float, ...]
    raw_poly: tuple[float, ...]
    target_kt: float
    target_kq: float
    cavitation_number: float
    acoustic_db: float
    valid_mask: int
    weight: float
    isolation_reason: str = ""


@dataclass(frozen=True)
class NormalizedBatch:
    """Normalized batch output along with isolation counters and scale stats."""

    batch_id: str
    policy_version: str
    revision: int
    samples: tuple[NormalizedSample, ...]
    stats: FeatureScaleStats
    frozen_rejected: bool = False
