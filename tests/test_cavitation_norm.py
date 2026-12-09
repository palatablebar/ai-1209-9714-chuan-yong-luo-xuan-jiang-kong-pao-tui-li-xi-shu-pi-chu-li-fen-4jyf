import math
import unittest

from prop_cav_reduce.cavitation_norm import (
    NormPolicyConfig,
    compute_shifted_feature_stats,
    is_dead_tap_value,
    normalize_tunnel_samples,
)
from prop_cav_reduce.hydro_ckpt_wal import StalePolicyError
from prop_cav_reduce.tunnel_run_intake import TunnelSample, build_padding_sample


def _make_sample(
    idx: int,
    j_val: float,
    sigma: float,
    re6: float = 2.5,
    pitch: float = 1.0,
    kt: float = 0.32,
    is_padding: bool = False,
) -> TunnelSample:
    return TunnelSample(
        sample_id=f"S-{idx}",
        run_id="RUN-NORM",
        blade_seq=idx,
        tap_id="tap-0",
        timestamp_ms=1000 + idx,
        advance_ratio=j_val,
        cavitation_number=sigma,
        reynolds_e6=re6,
        pitch_ratio=pitch,
        kt_measured=kt,
        kq_measured=0.04,
        acoustic_db=94.0,
        is_padding=is_padding,
    )


class TestCavitationNorm(unittest.TestCase):
    def test_shifted_stats_resist_large_offset_cancellation(self) -> None:
        policy = NormPolicyConfig(policy_version="v1.0-baseline", revision=1)
        offset = 1.0e8
        deltas = [0.1, 0.3, 0.5, 0.7]
        samples = [_make_sample(i, offset + d, 1.0 + d) for i, d in enumerate(deltas)]
        stats = compute_shifted_feature_stats(samples, policy)
        expected_std = math.sqrt(sum((d - 0.4) ** 2 for d in deltas) / 4.0)
        self.assertAlmostEqual(stats.means[0], offset + 0.4, places=5)
        self.assertAlmostEqual(stats.stds[0], expected_std, places=7)

    def test_zero_variance_channel_uses_min_scale_floor(self) -> None:
        policy = NormPolicyConfig(policy_version="v1.0-baseline", revision=1, min_scale_floor=1e-5)
        samples = [_make_sample(i, 0.75, 1.5, re6=3.0, pitch=1.1) for i in range(5)]
        batch = normalize_tunnel_samples("B-CONST", samples, policy)
        for std in batch.stats.stds:
            self.assertEqual(std, 1e-5)
        for item in batch.samples:
            self.assertEqual(item.valid_mask, 1)
            self.assertTrue(all(math.isfinite(v) for v in item.features))

    def test_dead_tap_sentinels_and_non_finite_isolated(self) -> None:
        policy = NormPolicyConfig(policy_version="v1.0-baseline", revision=1)
        samples = [
            _make_sample(0, 0.5, 1.2, kt=0.35),
            _make_sample(1, 0.7, 1.5, kt=0.28),
            _make_sample(2, -9999.0, 1.4, kt=0.30),
            _make_sample(3, 0.6, float("nan"), kt=0.31),
            _make_sample(4, 0.6, 1.3, kt=1e30),
        ]
        batch = normalize_tunnel_samples("B-SENT", samples, policy)
        self.assertEqual(batch.stats.valid_count, 2)
        self.assertEqual(batch.stats.sentinel_isolated, 2)
        self.assertEqual(batch.stats.non_finite_isolated, 1)
        self.assertEqual(batch.samples[2].valid_mask, 0)
        self.assertEqual(batch.samples[2].weight, 0.0)
        self.assertEqual(batch.samples[3].isolation_reason, "non_finite")

    def test_padding_slots_receive_zero_mask_and_do_not_shift_stats(self) -> None:
        policy = NormPolicyConfig(policy_version="v1.0-baseline", revision=1)
        real = [_make_sample(0, 0.5, 1.0), _make_sample(1, 0.9, 2.0)]
        padded = real + [build_padding_sample("BP", i, 1000) for i in range(6)]
        stats_real = compute_shifted_feature_stats(real, policy)
        stats_pad = compute_shifted_feature_stats(padded, policy)
        self.assertEqual(stats_real.means, stats_pad.means)
        self.assertEqual(stats_real.stds, stats_pad.stds)
        self.assertEqual(stats_pad.padding_masked, 6)
        norm_batch = normalize_tunnel_samples("BP", padded, policy, stats=stats_pad)
        for item in norm_batch.samples[2:]:
            self.assertEqual(item.valid_mask, 0)
            self.assertEqual(item.weight, 0.0)
            self.assertEqual(item.features, (0.0,) * 7)

    def test_frozen_or_mismatched_policy_rejected(self) -> None:
        frozen_pol = NormPolicyConfig(policy_version="v2.0-high-cav", revision=3, is_frozen=True)
        samples = [_make_sample(0, 0.5, 1.0)]
        with self.assertRaises(StalePolicyError):
            normalize_tunnel_samples("BF", samples, frozen_pol)
        pol_a = NormPolicyConfig(policy_version="v1.0-baseline", revision=1)
        pol_b = NormPolicyConfig(policy_version="v2.0-high-cav", revision=2)
        stats_a = compute_shifted_feature_stats(samples, pol_a)
        with self.assertRaises(StalePolicyError):
            normalize_tunnel_samples("BM", samples, pol_b, stats=stats_a)

    def test_extreme_scale_values_avoid_overflow(self) -> None:
        policy = NormPolicyConfig(policy_version="v1.0-baseline", revision=1, max_abs_feature=1e160)
        samples = [_make_sample(0, 1e-120, 1.0, re6=2.0), _make_sample(1, 2e-120, 1.5, re6=2.5)]
        stats = compute_shifted_feature_stats(samples, policy)
        self.assertTrue(all(math.isfinite(s) and s > 0.0 for s in stats.stds))
        self.assertTrue(is_dead_tap_value(-999.0)[0])
