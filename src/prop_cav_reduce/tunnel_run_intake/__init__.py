"""Cavitation tunnel run ingestion, window gating, and micro-batch slicing."""

from .contracts import (
    IntakeReport,
    MicroBatchSlice,
    TunnelSample,
    WindowGateConfig,
)
from .service import (
    build_padding_sample,
    canonical_sample_key,
    gate_tunnel_window,
    parse_tunnel_sample,
    slice_micro_batches,
)

__all__ = [
    "IntakeReport",
    "MicroBatchSlice",
    "TunnelSample",
    "WindowGateConfig",
    "build_padding_sample",
    "canonical_sample_key",
    "gate_tunnel_window",
    "parse_tunnel_sample",
    "slice_micro_batches",
]
