"""Contracts for tip-vortex acoustic outlier isolation and commit gating."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GatePolicy:
    """Versioned thresholds separating acoustic spikes from cavitation long-tails."""

    policy_version: str
    revision: int
    max_parity_drift: float = 1e-6
    acoustic_spike_db: float = 132.0
    residual_z_quarantine: float = 5.5
    tail_cavitation_sigma: float = 0.45
    tail_downweight: float = 0.65
    max_quarantine_ratio: float = 0.35
    is_frozen: bool = False


@dataclass(frozen=True)
class QuarantinedSample:
    """Record of an isolated tip-vortex acoustic spike or severe residual outlier."""

    sample_id: str
    run_id: str
    acoustic_db: float
    residual: float
    reason: str


@dataclass(frozen=True)
class GateDecision:
    """Commit gate verdict with quarantined records and per-sample weights."""

    batch_id: str
    policy_version: str
    revision: int
    verdict: str
    parity_diff: float
    kept_count: int
    tail_downweighted_count: int
    quarantined: tuple[QuarantinedSample, ...]
    effective_weights: dict[str, float]
    reason: str
    allow_commit: bool
