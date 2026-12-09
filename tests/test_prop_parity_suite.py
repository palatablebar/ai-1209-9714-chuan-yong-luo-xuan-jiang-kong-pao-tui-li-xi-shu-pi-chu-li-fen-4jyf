import unittest

from prop_cav_reduce.cavitation_norm import NormPolicyConfig
from prop_cav_reduce.prop_parity_suite import (
    generate_synthetic_tunnel_runs,
    run_five_way_parity,
    run_linear_benchmark,
)
from prop_cav_reduce.thrust_coeff_accum import AccumScheduleConfig


class TestPropParitySuite(unittest.TestCase):
    def test_five_way_parity_all_modes_match(self) -> None:
        samples = generate_synthetic_tunnel_runs(45, seed=29, include_padding=True, include_sentinels=True)
        pol = NormPolicyConfig(policy_version="v1.0-baseline", revision=1)
        acc = AccumScheduleConfig(policy_version="v1.0-baseline", revision=1)
        report = run_five_way_parity(samples, pol, acc, micro_batch_size=4, num_shards=3, tolerance=1e-11)
        self.assertTrue(report.passed)
        self.assertEqual(len(report.modes), 5)
        self.assertLess(report.max_coeff_diff, 1e-11)
        self.assertLess(report.max_weight_diff, 1e-11)

    def test_five_way_parity_under_large_baseline_offset(self) -> None:
        samples = generate_synthetic_tunnel_runs(36, seed=53, offset_bias=1.0e7, include_padding=True)
        pol = NormPolicyConfig(policy_version="v1.0-baseline", revision=1)
        acc = AccumScheduleConfig(policy_version="v1.0-baseline", revision=1)
        report = run_five_way_parity(samples, pol, acc, micro_batch_size=5, num_shards=4, tolerance=1e-10)
        self.assertTrue(report.passed)
        digests = {mode.moment_digest for mode in report.modes}
        self.assertEqual(len(digests), 1)

    def test_synthetic_generator_deterministic_and_tags_low_sigma(self) -> None:
        r1 = generate_synthetic_tunnel_runs(20, seed=101, include_padding=True)
        r2 = generate_synthetic_tunnel_runs(20, seed=101, include_padding=True)
        self.assertEqual(r1, r2)
        self.assertTrue(any(s.is_padding for s in r1))
        self.assertTrue(any(s.regime_tag == "low_sigma_tail" for s in r1))

    def test_linear_benchmark_returns_finite_tracemalloc_metrics(self) -> None:
        metrics = run_linear_benchmark(items=60, batch_size=15, seed=9)
        self.assertEqual(metrics.items, 60)
        self.assertGreater(metrics.throughput_items_per_sec, 0.0)
        self.assertGreater(metrics.peak_memory_kib, 0.0)
        self.assertLess(metrics.parity_diff, 1e-11)
        self.assertLess(metrics.linear_ratio_vs_half, 4.0)

    def test_parity_invariant_with_nonzero_initial_weights(self) -> None:
        samples = generate_synthetic_tunnel_runs(28, seed=71, include_padding=False)
        pol = NormPolicyConfig(policy_version="v1.0-baseline", revision=1)
        acc = AccumScheduleConfig(policy_version="v1.0-baseline", revision=1, clip_norm=1.5)
        init_w = (0.2, -0.3, 0.1, 0.05, -0.1, 0.15, -0.05)
        report = run_five_way_parity(
            samples, pol, acc, micro_batch_size=3, num_shards=3, init_weights=init_w, init_bias=0.25
        )
        self.assertTrue(report.passed)
        self.assertLess(report.max_weight_diff, 1e-11)
