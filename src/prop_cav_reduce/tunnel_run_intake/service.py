"""Ingestion, time-window gating, and deterministic slicing for tunnel runs."""

from typing import Any, Mapping, Sequence

from .contracts import (
    IntakeReport,
    MicroBatchSlice,
    TunnelSample,
    WindowGateConfig,
)


def canonical_sample_key(sample: TunnelSample) -> tuple[int, str, int, str, str]:
    """Return a deterministic ordering key placing real samples before padding."""
    pad_rank = 1 if sample.is_padding else 0
    return (pad_rank, sample.run_id, sample.blade_seq, sample.tap_id, sample.sample_id)


def _coerce_float(raw: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    value = raw.get(key, default)
    if value is None:
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _coerce_int(raw: Mapping[str, Any], key: str, default: int = 0) -> int:
    value = raw.get(key, default)
    if value is None:
        raise ValueError(f"missing integer field: {key}")
    return int(value)


def parse_tunnel_sample(raw: Mapping[str, Any]) -> TunnelSample:
    """Parse a raw dictionary payload into an immutable TunnelSample."""
    is_padding = bool(raw.get("is_padding", False))
    sample_id = str(raw.get("sample_id", "")).strip()
    run_id = str(raw.get("run_id", "")).strip()
    tap_id = str(raw.get("tap_id", "tap-0")).strip() or "tap-0"
    if not sample_id:
        raise ValueError("sample_id must be non-empty")
    blade_seq = _coerce_int(raw, "blade_seq", 0)
    timestamp_ms = _coerce_int(raw, "timestamp_ms", 0)
    return TunnelSample(
        sample_id=sample_id,
        run_id=run_id,
        blade_seq=blade_seq,
        tap_id=tap_id,
        timestamp_ms=timestamp_ms,
        advance_ratio=_coerce_float(raw, "advance_ratio", 0.0),
        cavitation_number=_coerce_float(raw, "cavitation_number", 0.0),
        reynolds_e6=_coerce_float(raw, "reynolds_e6", 0.0),
        pitch_ratio=_coerce_float(raw, "pitch_ratio", 1.0),
        kt_measured=_coerce_float(raw, "kt_measured", 0.0),
        kq_measured=_coerce_float(raw, "kq_measured", 0.0),
        acoustic_db=_coerce_float(raw, "acoustic_db", 80.0),
        is_padding=is_padding,
        regime_tag=str(raw.get("regime_tag", "subcavitating")).strip() or "subcavitating",
    )


def build_padding_sample(batch_id: str, slot_index: int, window_end_ms: int) -> TunnelSample:
    """Create a structural zero-contribution padding slot aligned to the window."""
    return TunnelSample(
        sample_id=f"PAD-{batch_id}-{slot_index:04d}",
        run_id="__pad__",
        blade_seq=slot_index,
        tap_id="pad-tap",
        timestamp_ms=window_end_ms,
        advance_ratio=0.0,
        cavitation_number=0.0,
        reynolds_e6=0.0,
        pitch_ratio=0.0,
        kt_measured=0.0,
        kq_measured=0.0,
        acoustic_db=0.0,
        is_padding=True,
        regime_tag="padding",
    )


def gate_tunnel_window(
    samples: Sequence[TunnelSample],
    config: WindowGateConfig,
) -> tuple[list[TunnelSample], dict[str, int]]:
    """Filter samples against [window_start - late_grace, window_end] bounds."""
    accepted: list[TunnelSample] = []
    reasons: dict[str, int] = {
        "future_window": 0,
        "expired_late": 0,
        "invalid_metadata": 0,
    }
    earliest_allowed = config.window_start_ms - config.late_grace_ms
    for item in samples:
        if item.is_padding:
            accepted.append(item)
            continue
        if not item.run_id or item.blade_seq < 0:
            reasons["invalid_metadata"] += 1
            continue
        if item.timestamp_ms > config.window_end_ms:
            reasons["future_window"] += 1
            continue
        if item.timestamp_ms < earliest_allowed:
            reasons["expired_late"] += 1
            continue
        accepted.append(item)
    return accepted, reasons


def slice_micro_batches(
    batch_id: str,
    raw_samples: Sequence[TunnelSample | Mapping[str, Any]],
    micro_batch_size: int,
    window_cfg: WindowGateConfig,
    pad_to_multiple: bool = False,
) -> IntakeReport:
    """Validate, window-gate, canonically sort, and slice samples into micro-batches."""
    if micro_batch_size <= 0:
        raise ValueError("micro_batch_size must be positive")
    if micro_batch_size > window_cfg.max_batch_size:
        raise ValueError("micro_batch_size exceeds WindowGateConfig.max_batch_size")

    parsed: list[TunnelSample] = []
    invalid_meta = 0
    for entry in raw_samples:
        if isinstance(entry, TunnelSample):
            parsed.append(entry)
        else:
            try:
                parsed.append(parse_tunnel_sample(entry))
            except (TypeError, ValueError):
                invalid_meta += 1

    gated, gate_reasons = gate_tunnel_window(parsed, window_cfg)
    gate_reasons["invalid_metadata"] += invalid_meta

    real_items = sorted(
        (item for item in gated if not item.is_padding),
        key=canonical_sample_key,
    )
    existing_pads = [item for item in gated if item.is_padding]
    combined: list[TunnelSample] = list(real_items) + existing_pads

    if pad_to_multiple and combined:
        remainder = len(combined) % micro_batch_size
        if remainder != 0:
            needed = micro_batch_size - remainder
            for idx in range(needed):
                combined.append(
                    build_padding_sample(batch_id, len(existing_pads) + idx, window_cfg.window_end_ms)
                )

    slices: list[MicroBatchSlice] = []
    for slice_idx in range(0, len(combined), micro_batch_size):
        chunk = tuple(combined[slice_idx : slice_idx + micro_batch_size])
        pad_cnt = sum(1 for item in chunk if item.is_padding)
        valid_cnt = len(chunk) - pad_cnt
        slices.append(
            MicroBatchSlice(
                slice_id=f"{batch_id}-s{len(slices):03d}",
                batch_id=batch_id,
                slice_index=len(slices),
                window_start_ms=window_cfg.window_start_ms,
                window_end_ms=window_cfg.window_end_ms,
                samples=chunk,
                valid_count=valid_cnt,
                padding_count=pad_cnt,
            )
        )

    total_padding = sum(1 for item in combined if item.is_padding)
    return IntakeReport(
        batch_id=batch_id,
        accepted=tuple(combined),
        slices=tuple(slices),
        rejected_future=gate_reasons["future_window"],
        rejected_expired=gate_reasons["expired_late"],
        rejected_invalid_meta=gate_reasons["invalid_metadata"],
        padding_slots=total_padding,
        rejection_reasons=gate_reasons,
    )
