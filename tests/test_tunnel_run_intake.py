import unittest

from prop_cav_reduce.tunnel_run_intake import (
    TunnelSample,
    WindowGateConfig,
    build_padding_sample,
    canonical_sample_key,
    gate_tunnel_window,
    parse_tunnel_sample,
    slice_micro_batches,
)


def _sample(sample_id: str, run_id: str, blade_seq: int, ts_ms: int, is_padding: bool = False) -> TunnelSample:
    return TunnelSample(
        sample_id=sample_id,
        run_id=run_id,
        blade_seq=blade_seq,
        tap_id="tap-a",
        timestamp_ms=ts_ms,
        advance_ratio=0.72,
        cavitation_number=1.35,
        reynolds_e6=2.4,
        pitch_ratio=1.05,
        kt_measured=0.31,
        kq_measured=0.044,
        acoustic_db=95.0,
        is_padding=is_padding,
    )


class TestTunnelRunIntake(unittest.TestCase):
    def test_future_window_leakage_is_blocked(self) -> None:
        cfg = WindowGateConfig(window_start_ms=10_000, window_end_ms=20_000, late_grace_ms=1000)
        samples = [
            _sample("S1", "RUN-1", 1, 15_000),
            _sample("S-FUTURE", "RUN-1", 2, 20_001),
        ]
        accepted, reasons = gate_tunnel_window(samples, cfg)
        self.assertEqual([s.sample_id for s in accepted], ["S1"])
        self.assertEqual(reasons["future_window"], 1)

    def test_expired_late_sample_rejected(self) -> None:
        cfg = WindowGateConfig(window_start_ms=10_000, window_end_ms=20_000, late_grace_ms=1500)
        samples = [
            _sample("S-GRACE", "RUN-1", 1, 8_500),
            _sample("S-OLD", "RUN-1", 2, 8_499),
        ]
        accepted, reasons = gate_tunnel_window(samples, cfg)
        self.assertEqual([s.sample_id for s in accepted], ["S-GRACE"])
        self.assertEqual(reasons["expired_late"], 1)

    def test_canonical_sorting_and_micro_batch_padding(self) -> None:
        cfg = WindowGateConfig(window_start_ms=1000, window_end_ms=2000)
        raw = [
            _sample("S2", "RUN-B", 2, 1500),
            _sample("S1", "RUN-A", 1, 1500),
            _sample("S3", "RUN-A", 0, 1500),
        ]
        report = slice_micro_batches("B1", raw, micro_batch_size=2, window_cfg=cfg, pad_to_multiple=True)
        self.assertEqual(report.accepted_real_count, 3)
        self.assertEqual(report.padding_slots, 1)
        self.assertEqual(len(report.slices), 2)
        self.assertEqual([s.sample_id for s in report.slices[0].samples], ["S3", "S1"])
        self.assertEqual(report.slices[1].valid_count, 1)
        self.assertEqual(report.slices[1].padding_count, 1)

    def test_parse_tunnel_sample_and_invalid_metadata_isolated(self) -> None:
        cfg = WindowGateConfig(window_start_ms=1000, window_end_ms=2000)
        raw = [
            {
                "sample_id": "RAW-1",
                "run_id": "RUN-1",
                "blade_seq": 0,
                "timestamp_ms": 1500,
                "advance_ratio": 0.6,
                "cavitation_number": 1.1,
                "reynolds_e6": 2.0,
                "pitch_ratio": 1.0,
                "kt_measured": 0.35,
                "kq_measured": 0.05,
                "acoustic_db": 92.0,
            },
            {"sample_id": "", "run_id": "RUN-1", "blade_seq": 1, "timestamp_ms": 1500},
            {"sample_id": "NEG-SEQ", "run_id": "RUN-1", "blade_seq": -1, "timestamp_ms": 1500},
        ]
        report = slice_micro_batches("B2", raw, micro_batch_size=4, window_cfg=cfg)
        self.assertEqual(report.accepted_real_count, 1)
        self.assertEqual(report.rejected_invalid_meta, 2)

    def test_padding_builder_places_padding_after_real_samples(self) -> None:
        real = _sample("S1", "RUN-Z", 99, 1000)
        pad = build_padding_sample("B3", 0, 1000)
        self.assertLess(canonical_sample_key(real), canonical_sample_key(pad))
        parsed = parse_tunnel_sample({"sample_id": "P0", "is_padding": True, "timestamp_ms": 1000})
        self.assertTrue(parsed.is_padding)

    def test_invalid_window_or_batch_size_raises(self) -> None:
        with self.assertRaises(ValueError):
            WindowGateConfig(window_start_ms=500, window_end_ms=400)
        cfg = WindowGateConfig(window_start_ms=100, window_end_ms=200, max_batch_size=4)
        with self.assertRaises(ValueError):
            slice_micro_batches("B4", [_sample("S1", "R", 0, 150)], micro_batch_size=8, window_cfg=cfg)
