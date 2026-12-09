"""Contracts for five-way parity verification and linear memory benchmarks."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ParityModeResult:
    """Outputs captured for one execution topology (single/micro/full/shuffled/sharded)."""

    mode: str
    sample_count: int
    coefficients: tuple[float, ...]
    intercept: float
    accum_weights: tuple[float, ...]
    accum_bias: float
    moment_digest: str


@dataclass(frozen=True)
class FiveWayParityReport:
    """Cross-topology equivalence summary across all five execution modes."""

    policy_version: str
    sample_count: int
    modes: tuple[ParityModeResult, ...]
    max_coeff_diff: float
    max_weight_diff: float
    passed: bool
    tolerance: float


@dataclass(frozen=True)
class BenchMetrics:
    """Linear scaling and tracemalloc peak memory metrics."""

    items: int
    batch_size: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_slice_ms: float
    peak_memory_kib: float
    linear_ratio_vs_half: float
    parity_diff: float
