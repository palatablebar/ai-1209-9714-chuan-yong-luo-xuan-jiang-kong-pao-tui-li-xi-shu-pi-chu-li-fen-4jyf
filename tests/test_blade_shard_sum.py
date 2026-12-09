import random
import unittest

from prop_cav_reduce.blade_shard_sum import (
    merge_shard_moments,
    predict_kt,
    solve_normal_equations,
    summarize_shard,
)
from prop_cav_reduce.cavitation_norm import NormPolicyConfig, normalize_tunnel_samples
from prop_cav_reduce.hydro_ckpt_wal import StalePolicyError
from prop_cav_reduce.prop_parity_suite import generate_synthetic_tunnel_runs
from prop_cav_reduce.tunnel_run_intake import build_padding_sample


class TestBladeShardSum(unittest.TestCase):
    def test_centered_merge_avoids_large_offset_cancellation(self) -> None:
        policy = NormPolicyConfig(policy_version="v1.0-baseline", revision=1)
        runs = generate_synthetic_tunnel_runs(30, seed=5, offset_bias=1.0e8, include_padding=False)
        norm = normalize_tunnel_samples("OFF", runs, policy)
        sh_a = summarize_shard("a", norm.samples[:12], "v1.0-baseline", use_raw_poly=True)
        sh_b = summarize_shard("b", norm.samples[12:], "v1.0-baseline", use_raw_poly=True)
        merged = merge_shard_moments([sh_a, sh_b], "v1.0-baseline")
        full = summarize_shard("full", norm.samples, "v1.0-baseline", use_raw_poly=True)
        self.assertEqual(merged.count, full.count)
        for a, b in zip(merged.mean_x, full.mean_x):
            self.assertLess(abs(a - b) / max(1.0, abs(b)), 1e-12)
        for a, b in zip(merged.m2_x, full.m2_x):
            self.assertLess(abs(a - b) / max(1.0, abs(b)), 1e-7)

    def test_permutation_and_shard_split_invariance(self) -> None:
        policy = NormPolicyConfig(policy_version="v1.0-baseline", revision=1)
        runs = generate_synthetic_tunnel_runs(36, seed=19, include_padding=True)
        norm = normalize_tunnel_samples("PERM", runs, policy)
        full_sol = solve_normal_equations(
            summarize_shard("full", norm.samples, "v1.0-baseline"),
            ridge_lambda=1e-4,
        )

        shuffled = list(norm.samples)
        random.Random(99).shuffle(shuffled)
        shards = [
            summarize_shard("s0", shuffled[:7], "v1.0-baseline"),
            summarize_shard("s1", shuffled[7:21], "v1.0-baseline"),
            summarize_shard("s2", shuffled[21:], "v1.0-baseline"),
        ]
        merged = merge_shard_moments(list(reversed(shards)), "v1.0-baseline")
        sh_sol = solve_normal_equations(merged, ridge_lambda=1e-4)

        for a, b in zip(full_sol.coefficients, sh_sol.coefficients):
            self.assertAlmostEqual(a, b, places=12)
        self.assertAlmostEqual(full_sol.intercept, sh_sol.intercept, places=12)

    def test_empty_and_all_padding_shards_safely_ignored(self) -> None:
        policy = NormPolicyConfig(policy_version="v1.0-baseline", revision=1)
        runs = generate_synthetic_tunnel_runs(16, seed=3, include_padding=False)
        pads = [build_padding_sample("EP", i, 1000) for i in range(6)]
        norm_real = normalize_tunnel_samples("R", runs, policy)
        norm_pad = normalize_tunnel_samples("P", pads, policy, stats=norm_real.stats)

        sh_real = summarize_shard("real", norm_real.samples, "v1.0-baseline")
        sh_pad = summarize_shard("pad", norm_pad.samples, "v1.0-baseline")
        self.assertEqual(sh_pad.count, 0)
        merged = merge_shard_moments([sh_pad, sh_real, sh_pad], "v1.0-baseline")
        self.assertEqual(merged.count, sh_real.count)
        self.assertEqual(merged.mean_y, sh_real.mean_y)

    def test_normal_equations_solve_accurate_kt_predictions(self) -> None:
        policy = NormPolicyConfig(policy_version="v1.0-baseline", revision=1)
        runs = generate_synthetic_tunnel_runs(80, seed=42, include_padding=False)
        norm = normalize_tunnel_samples("FIT", runs, policy)
        moments = summarize_shard("fit", norm.samples, "v1.0-baseline")
        sol = solve_normal_equations(moments, ridge_lambda=1e-6)
        self.assertLess(sol.residual_rms, 0.01)
        pred = predict_kt(sol, norm.samples[0].features)
        self.assertAlmostEqual(pred, norm.samples[0].target_kt, delta=0.02)

    def test_empty_moments_normal_solution_is_zero(self) -> None:
        empty = summarize_shard("empty", [], "v1.0-baseline")
        sol = solve_normal_equations(empty)
        self.assertEqual(sol.sample_count, 0)
        self.assertEqual(sol.coefficients, (0.0,) * 7)
        self.assertEqual(sol.intercept, 0.0)

    def test_mixed_policy_version_shards_raise_stale_error(self) -> None:
        pol1 = NormPolicyConfig(policy_version="v1.0-baseline", revision=1)
        pol2 = NormPolicyConfig(policy_version="v2.0-high-cav", revision=2)
        runs = generate_synthetic_tunnel_runs(10, seed=7, include_padding=False)
        n1 = normalize_tunnel_samples("A", runs[:5], pol1)
        n2 = normalize_tunnel_samples("B", runs[5:], pol2)
        s1 = summarize_shard("s1", n1.samples, "v1.0-baseline")
        s2 = summarize_shard("s2", n2.samples, "v2.0-high-cav")
        with self.assertRaises(StalePolicyError):
            merge_shard_moments([s1, s2], "v1.0-baseline")
