"""Hydrodynamic feature normalization, sentinel isolation, and padding masks."""

from .contracts import (
    DEAD_TAP_SENTINELS,
    POLY_FEATURE_NAMES,
    FeatureScaleStats,
    NormalizedBatch,
    NormalizedSample,
    NormPolicyConfig,
)
from .service import (
    compute_shifted_feature_stats,
    extract_poly_features,
    is_dead_tap_value,
    normalize_tunnel_samples,
)

__all__ = [
    "DEAD_TAP_SENTINELS",
    "FeatureScaleStats",
    "NormPolicyConfig",
    "NormalizedBatch",
    "NormalizedSample",
    "POLY_FEATURE_NAMES",
    "compute_shifted_feature_stats",
    "extract_poly_features",
    "is_dead_tap_value",
    "normalize_tunnel_samples",
]
