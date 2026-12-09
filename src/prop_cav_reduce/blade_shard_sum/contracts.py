"""Contracts for centered parallel shard moments and normal-equation solutions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ShardMoments:
    """Centered first- and second-order hydrodynamic shard summary."""

    shard_id: str
    policy_version: str
    count: int
    feature_dim: int
    mean_x: tuple[float, ...]
    mean_y: float
    mean_kq: float
    m2_x: tuple[float, ...]
    cov_xx: tuple[tuple[float, ...], ...]
    cov_xy: tuple[float, ...]
    m2_y: float
    weight_sum: float
    canonical_digest: str


@dataclass(frozen=True)
class NormalEquationSolution:
    """Closed-form polynomial ridge regression solution from merged moments."""

    policy_version: str
    sample_count: int
    ridge_lambda: float
    coefficients: tuple[float, ...]
    intercept: float
    residual_rms: float
    condition_proxy: float
    merged_moments: ShardMoments
