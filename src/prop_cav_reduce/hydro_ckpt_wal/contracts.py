"""Contracts and exceptions for SQLite WAL operating-condition checkpoints."""

from dataclasses import dataclass


class LedgerError(Exception):
    """Base error raised by the hydrodynamic checkpoint ledger."""


class OptimisticLockError(LedgerError):
    """Raised when a caller provides a stale expected revision."""


class StalePolicyError(LedgerError):
    """Raised when an operation references a frozen or non-active policy version."""


class PayloadConflictError(LedgerError):
    """Raised when an existing batch_id is replayed with a different payload digest."""


class BatchWithdrawnError(LedgerError):
    """Raised when a retry or replay targets a batch already withdrawn/retracted.

    Withdrawal tombstones are durable: idempotent retries, policy rollbacks and
    concurrent replays must never resurrect a withdrawn batch.
    """


class ReconciliationError(LedgerError):
    """Raised when recovery reconciliation cannot produce a verifiable account."""


@dataclass(frozen=True)
class PolicyVersionRecord:
    """Operating-condition policy parameters governing normalization and gating."""

    policy_version: str
    revision: int
    scale_floor: float
    ridge_lambda: float
    base_lr: float
    decay_rate: float
    clip_norm: float
    acoustic_spike_db: float
    is_active: bool
    frozen: bool


@dataclass(frozen=True)
class CheckpointSnapshot:
    """Persisted hydrodynamic regression and normal-equation checkpoint."""

    checkpoint_id: str
    batch_id: str
    policy_version: str
    revision: int
    step_index: int
    weights: tuple[float, ...]
    bias: float
    normal_coeffs: tuple[float, ...]
    normal_intercept: float
    sample_count: int
    status: str


@dataclass(frozen=True)
class CommitReceipt:
    """Result of committing a cavitation tunnel batch to the WAL ledger."""

    batch_id: str
    policy_version: str
    revision: int
    deduplicated: bool
    status: str
    checkpoint_id: str
    payload_digest: str
    message: str


@dataclass(frozen=True)
class RollbackReceipt:
    """Outcome of rolling back to an earlier operating-condition policy version."""

    from_version: str
    to_version: str
    new_revision: int
    frozen_batches: int
    frozen_checkpoints: int
    restored_checkpoint_id: str
