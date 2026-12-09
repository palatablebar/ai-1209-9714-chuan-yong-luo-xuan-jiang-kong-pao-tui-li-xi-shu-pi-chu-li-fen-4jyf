"""Data contracts for cavitation tunnel run ingestion and micro-batch slicing."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TunnelSample:
    """Single hydrodynamic pressure-tap measurement from a cavitation tunnel run."""

    sample_id: str
    run_id: str
    blade_seq: int
    tap_id: str
    timestamp_ms: int
    advance_ratio: float
    cavitation_number: float
    reynolds_e6: float
    pitch_ratio: float
    kt_measured: float
    kq_measured: float
    acoustic_db: float
    is_padding: bool = False
    regime_tag: str = "subcavitating"


@dataclass(frozen=True)
class WindowGateConfig:
    """Operating time-window bounds and micro-batch capacity rules."""

    window_start_ms: int
    window_end_ms: int
    late_grace_ms: int = 2500
    max_batch_size: int = 512

    def __post_init__(self) -> None:
        if self.window_end_ms < self.window_start_ms:
            raise ValueError("window_end_ms must be >= window_start_ms")
        if self.late_grace_ms < 0:
            raise ValueError("late_grace_ms must be non-negative")
        if self.max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")


@dataclass(frozen=True)
class MicroBatchSlice:
    """Fixed-order micro-batch slice produced from gated tunnel samples."""

    slice_id: str
    batch_id: str
    slice_index: int
    window_start_ms: int
    window_end_ms: int
    samples: tuple[TunnelSample, ...]
    valid_count: int
    padding_count: int


@dataclass(frozen=True)
class IntakeReport:
    """Summary of ingested, rejected, padded, and sliced tunnel samples."""

    batch_id: str
    accepted: tuple[TunnelSample, ...]
    slices: tuple[MicroBatchSlice, ...]
    rejected_future: int
    rejected_expired: int
    rejected_invalid_meta: int
    padding_slots: int
    rejection_reasons: dict[str, int] = field(default_factory=dict)

    @property
    def accepted_real_count(self) -> int:
        return sum(1 for item in self.accepted if not item.is_padding)
