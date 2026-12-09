"""Contracts for recovery reconciliation (复原对账) and release decisions."""

from dataclasses import dataclass, field
from typing import Any


# Exclusion categories — nothing in these categories enters the reconciled account.
EXCL_WITHDRAWN_BATCH = "withdrawn_batch"
EXCL_BAD_TAP_HOLE = "bad_tap_hole"
EXCL_NON_FINITE = "non_finite_reading"
EXCL_ABNORMAL_SPIKE = "abnormal_spike"
EXCL_WINDOW_REJECTED = "window_rejected"
EXCL_INVALID_METADATA = "invalid_metadata"
EXCL_PADDING = "padding_slot"

STRATEGY_FULL = "full_recompute"
STRATEGY_STAGED = "staged_release"
STRATEGY_AUTO = "auto"

PUBLICATION_PUBLISHED = "PUBLISHED"
PUBLICATION_DEGRADED = "DEGRADED"
PUBLICATION_RECONCILING = "RECONCILING"


class RecoveryError(Exception):
    """Base error for recovery reconciliation failures."""


class ReconciliationParityError(RecoveryError):
    """Raised when out-of-order shards cannot reproduce the full-round fit."""


class ReleaseNotReadyError(RecoveryError):
    """Raised when publication is requested before parity/coverage checks pass."""


@dataclass(frozen=True)
class RecoveryPolicy:
    """Tunable reconciliation parity, cost-planning, and release gates."""

    parity_tolerance: float = 1e-9
    # At or below this many healthy samples the system prefers one full recompute
    # (the 千组 / thousand-group recovery baseline lives in this regime).
    full_recompute_max_samples: int = 1000
    # Hard wall-clock estimate budget for a single full-round recompute.
    full_recompute_budget_ms: float = 2000.0
    # Conservative per-sample cost model (Decimal moment passes dominate).
    estimated_ms_per_sample: float = 0.05
    # Staged release emits one warning per stage; above this churn the system
    # prefers the single full recompute to avoid repeated alerts.
    max_stage_alerts: int = 6
    min_staged_batches: int = 2
    # When > 0, partition healthy samples into exactly this many shards for the
    # out-of-order shard parity check; 0 keeps the stored micro-batch layout.
    shard_count: int = 0
    shard_shuffle_seed: int = 20261209
    # Bench guardrails: recovery may cost at most this multiple of the like-for-like
    # full-round recompute baseline (extra gate/accounting/persistence stages plus
    # timing-noise margin). The requirement is that recovery stays in the same
    # O(N) baseline envelope rather than regressing to a higher complexity class;
    # measured ratios at 1000 groups are ~1.7x time / ~1.4x peak memory.
    bench_time_ratio_limit: float = 2.5
    bench_memory_ratio_limit: float = 1.8


@dataclass(frozen=True)
class ExcludedRecord:
    """One sample or batch deliberately kept out of the reconciled account."""

    category: str
    batch_id: str
    sample_id: str
    reason: str
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BatchAccount:
    """Per-batch reconciliation accounting line."""

    batch_id: str
    status: str
    included: bool
    raw_samples: int
    accepted_real: int
    padding_slots: int
    window_rejected: int
    invalid_meta: int
    bad_hole_count: int
    spike_count: int
    tail_downweighted: int
    kept_count: int
    shard_count: int
    shard_digests: tuple[str, ...] = ()


@dataclass(frozen=True)
class ShardAccount:
    """One out-of-order shard participating in the reconciled merge."""

    shard_id: str
    batch_id: str
    arrival_order: int
    sample_count: int
    digest: str


@dataclass(frozen=True)
class RecoveryPlan:
    """System decision between full recompute and staged batch release."""

    strategy: str
    reasons: tuple[str, ...]
    healthy_batches: int
    healthy_samples: int
    shard_count: int
    estimated_full_ms: float
    estimated_staged_ms: float
    max_stage_alerts: int
    budget_ms: float
    decision_rule: str


@dataclass(frozen=True)
class ReconciliationReport:
    """Full 复原对账 result: exclusions, accounts, shard/full parity, publication."""

    reconciliation_id: str
    strategy: str
    status: str
    policy_version: str
    started_at: str
    finished_at: str
    elapsed_ms: float
    plan: RecoveryPlan | None
    accounted_batch_ids: tuple[str, ...]
    excluded_batch_ids: tuple[str, ...]
    accounts: tuple[BatchAccount, ...]
    shards: tuple[ShardAccount, ...]
    exclusions: tuple[ExcludedRecord, ...]
    exclusion_counts: dict[str, int]
    total_raw_samples: int
    accounted_samples: int
    effective_samples: int
    quarantined_spikes: tuple[str, ...]
    tail_downweighted: tuple[str, ...]
    full_coefficients: tuple[float, ...]
    full_intercept: float
    shard_coefficients: tuple[float, ...]
    shard_intercept: float
    full_digest: str
    shard_digest: str
    shard_parity_diff: float
    parity_passed: bool
    coverage_complete: bool
    gate_verdict: str
    publication_state: str = PUBLICATION_PUBLISHED
    published: bool = False
    alert_timeline: tuple[dict[str, Any], ...] = ()
    stage_events: tuple[dict[str, Any], ...] = ()
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly plain dictionary (nested dataclasses become dicts)."""
        from dataclasses import asdict

        return asdict(self)


@dataclass(frozen=True)
class RecoveryBenchMetrics:
    """Thousand-group recovery cost vs the full-round recompute baseline."""

    items: int
    batch_size: int
    seed: int
    recovery_elapsed_ms: float
    baseline_elapsed_ms: float
    recovery_peak_kib: float
    baseline_peak_kib: float
    time_ratio: float
    memory_ratio: float
    time_limit_ratio: float
    memory_limit_ratio: float
    within_baseline: bool
    parity_diff: float
    excluded_withdrawn_batches: int
    excluded_bad_holes: int
    excluded_spikes: int
    accounted_samples: int
