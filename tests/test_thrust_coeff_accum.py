import random
import unittest

from prop_cav_reduce.cavitation_norm import NormPolicyConfig, normalize_tunnel_samples
from prop_cav_reduce.hydro_ckpt_wal import StalePolicyError
from prop_cav_reduce.prop_parity_suite import generate_synthetic_tunnel_runs
from prop_cav_reduce.thrust_coeff_accum import (
    AccumScheduleConfig,
    accumulate_micro_batch_gradients,
    apply_accumulated_step,
    create_accumulator_state,
    merge_accumulator_states,
    scheduled_lr,
)
from prop_cav_reduce.tunnel_run_intake import build_padding_sample


class TestThrustCoeffAccum(unittest.TestCase):
    def test_micro_batch_matches_full_batch_gradient_update(self) -> None:
        pol = NormPolicyConfig(policy_version="v1.0-baseline", revision=1)
        cfg = AccumScheduleConfig(policy_version="v1.0-baseline", revision=1, base_lr=0.1, ridge_lambda=1e-4)
        runs = generate_synthetic_tunnel_runs(30, seed=13, include_padding=True)
        norm = normalize_tunnel_samples("ACC", runs, pol)

        full_st = create_accumulator_state("v1.0-baseline", 1)
        full_st = accumulate_micro_batch_gradients(full_st, norm.samples, cfg)
        full_res = apply_accumulated_step(full_st, cfg)

        micro_st = create_accumulator_state("v1.0-baseline", 1)
        for i in range(0, len(norm.samples), 4):
            micro_st = accumulate_micro_batch_gradients(micro_st, norm.samples[i : i + 4], cfg)
        micro_res = apply_accumulated_step(micro_st, cfg)

        for a, b in zip(full_res.state.weights, micro_res.state.weights):
            self.assertAlmostEqual(a, b, places=13)
        self.assertAlmostEqual(full_res.state.bias, micro_res.state.bias, places=13)

    def test_all_padding_batch_produces_zero_update(self) -> None:
        pol = NormPolicyConfig(policy_version="v1.0-baseline", revision=1)
        cfg = AccumScheduleConfig(policy_version="v1.0-baseline", revision=1)
        pads = [build_padding_sample("PAD", i, 1000) for i in range(5)]
        norm = normalize_tunnel_samples("PAD", pads, pol)
        init_w = (0.2, -0.1, 0.05, 0.0, 0.1, -0.2, 0.3)
        st = create_accumulator_state("v1.0-baseline", 1, weights=init_w, bias=0.45, step_index=2)
        st = accumulate_micro_batch_gradients(st, norm.samples, cfg)
        res = apply_accumulated_step(st, cfg)
        self.assertFalse(res.applied)
        self.assertEqual(res.reason, "zero_valid_samples")
        self.assertEqual(res.state.weights, init_w)
        self.assertEqual(res.state.bias, 0.45)
        self.assertEqual(res.state.step_index, 2)

    def test_gradient_norm_clipping_caps_update_magnitude(self) -> None:
        pol = NormPolicyConfig(policy_version="v1.0-baseline", revision=1)
        cfg = AccumScheduleConfig(policy_version="v1.0-baseline", revision=1, clip_norm=0.25, base_lr=0.5)
        runs = generate_synthetic_tunnel_runs(12, seed=21, include_padding=False)
        norm = normalize_tunnel_samples("CLIP", runs, pol)
        st = create_accumulator_state("v1.0-baseline", 1, weights=[5.0] * 7, bias=2.0)
        st = accumulate_micro_batch_gradients(st, norm.samples, cfg)
        res = apply_accumulated_step(st, cfg)
        self.assertTrue(res.clipped)
        self.assertGreater(res.batch_grad_norm, 0.25)
        self.assertAlmostEqual(res.state.last_update_norm, 0.25, places=12)

    def test_lr_decay_schedule_respects_min_floor(self) -> None:
        cfg = AccumScheduleConfig(
            policy_version="v1.0-baseline",
            revision=1,
            base_lr=0.1,
            decay_rate=0.5,
            min_lr=0.01,
        )
        self.assertAlmostEqual(scheduled_lr(cfg, 0), 0.1, places=12)
        self.assertAlmostEqual(scheduled_lr(cfg, 2), 0.025, places=12)
        self.assertAlmostEqual(scheduled_lr(cfg, 10), 0.01, places=12)

    def test_merge_shard_accumulators_matches_shuffled_single_stream(self) -> None:
        pol = NormPolicyConfig(policy_version="v1.0-baseline", revision=1)
        cfg = AccumScheduleConfig(policy_version="v1.0-baseline", revision=1)
        runs = generate_synthetic_tunnel_runs(25, seed=8, include_padding=True)
        norm = normalize_tunnel_samples("SH", runs, pol)
        shuffled = list(norm.samples)
        random.Random(31).shuffle(shuffled)

        s1 = accumulate_micro_batch_gradients(create_accumulator_state("v1.0-baseline", 1), shuffled[:9], cfg)
        s2 = accumulate_micro_batch_gradients(create_accumulator_state("v1.0-baseline", 1), shuffled[9:], cfg)
        merged = merge_accumulator_states([s2, s1], cfg)
        res_merged = apply_accumulated_step(merged, cfg)

        ref = accumulate_micro_batch_gradients(create_accumulator_state("v1.0-baseline", 1), norm.samples, cfg)
        res_ref = apply_accumulated_step(ref, cfg)
        for a, b in zip(res_merged.state.weights, res_ref.state.weights):
            self.assertAlmostEqual(a, b, places=13)

    def test_frozen_config_rejects_accumulation_and_step(self) -> None:
        pol = NormPolicyConfig(policy_version="v1.0-baseline", revision=1)
        frozen_cfg = AccumScheduleConfig(policy_version="v1.0-baseline", revision=1, is_frozen=True)
        runs = generate_synthetic_tunnel_runs(6, seed=1, include_padding=False)
        norm = normalize_tunnel_samples("FZ", runs, pol)
        st = create_accumulator_state("v1.0-baseline", 1)
        with self.assertRaises(StalePolicyError):
            accumulate_micro_batch_gradients(st, norm.samples, frozen_cfg)
        with self.assertRaises(StalePolicyError):
            apply_accumulated_step(st, frozen_cfg)
