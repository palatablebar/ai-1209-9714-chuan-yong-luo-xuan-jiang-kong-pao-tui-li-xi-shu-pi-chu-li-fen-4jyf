import unittest

from prop_cav_reduce.blade_shard_sum import solve_normal_equations, summarize_shard
from prop_cav_reduce.cavitation_norm import NormPolicyConfig, normalize_tunnel_samples
from prop_cav_reduce.prop_parity_suite import generate_synthetic_tunnel_runs
from prop_cav_reduce.tunnel_run_intake import TunnelSample
from prop_cav_reduce.vortex_outlier_gate import (
    GatePolicy,
    apply_gate_weights,
    evaluate_vortex_gate,
)


class TestVortexOutlierGate(unittest.TestCase):
    def _build_norm_and_sol(self, extra_samples=()):
        pol = NormPolicyConfig(policy_version="v1.0-baseline", revision=1)
        base = generate_synthetic_tunnel_runs(24, seed=15, include_padding=False)
        all_samples = list(base) + list(extra_samples)
        norm = normalize_tunnel_samples("GATE", all_samples, pol)
        sol = solve_normal_equations(summarize_shard("g", norm.samples, "v1.0-baseline"))
        return norm, sol

    def test_tip_vortex_spike_quarantined_while_low_sigma_tail_preserved(self) -> None:
        spike = TunnelSample(
            sample_id="SPIKE-1",
            run_id="RUN-S",
            blade_seq=0,
            tap_id="tap-0",
            timestamp_ms=1000,
            advance_ratio=0.68,
            cavitation_number=1.5,
            reynolds_e6=2.6,
            pitch_ratio=1.0,
            kt_measured=2.85,
            kq_measured=0.3,
            acoustic_db=148.0,
        )
        tail = TunnelSample(
            sample_id="TAIL-LOW-SIGMA",
            run_id="RUN-T",
            blade_seq=1,
            tap_id="tap-1",
            timestamp_ms=1005,
            advance_ratio=0.72,
            cavitation_number=0.35,
            reynolds_e6=2.5,
            pitch_ratio=1.0,
            kt_measured=0.31,
            kq_measured=0.042,
            acoustic_db=106.0,
            regime_tag="low_sigma_tail",
        )
        norm, sol = self._build_norm_and_sol([spike, tail])
        policy = GatePolicy(policy_version="v1.0-baseline", revision=1, tail_downweight=0.65)
        decision = evaluate_vortex_gate("G1", norm.samples, sol, 0.0, policy, "v1.0-baseline")

        self.assertTrue(decision.allow_commit)
        self.assertEqual(decision.verdict, "QUARANTINE_PARTIAL")
        self.assertEqual([q.sample_id for q in decision.quarantined], ["SPIKE-1"])
        self.assertEqual(decision.effective_weights["SPIKE-1"], 0.0)
        self.assertEqual(decision.effective_weights["TAIL-LOW-SIGMA"], 0.65)

        weighted = apply_gate_weights(norm.samples, decision)
        spike_item = next(s for s in weighted if s.sample_id == "SPIKE-1")
        self.assertEqual(spike_item.valid_mask, 0)
        self.assertEqual(spike_item.isolation_reason, "vortex_quarantined")

    def test_stale_policy_version_freezes_commit(self) -> None:
        norm, sol = self._build_norm_and_sol()
        stale_gate = GatePolicy(policy_version="v2.0-high-cav", revision=4)
        decision = evaluate_vortex_gate("G2", norm.samples, sol, 0.0, stale_gate, "v1.0-baseline")
        self.assertFalse(decision.allow_commit)
        self.assertEqual(decision.verdict, "FREEZE_STALE")

    def test_excessive_parity_drift_blocks_commit(self) -> None:
        norm, sol = self._build_norm_and_sol()
        policy = GatePolicy(policy_version="v1.0-baseline", revision=1, max_parity_drift=1e-8)
        decision = evaluate_vortex_gate("G3", norm.samples, sol, 5e-4, policy, "v1.0-baseline")
        self.assertFalse(decision.allow_commit)
        self.assertEqual(decision.verdict, "REJECT_PARITY")

    def test_excess_quarantine_ratio_blocks_corrupted_batch(self) -> None:
        pol = NormPolicyConfig(policy_version="v1.0-baseline", revision=1)
        clean = generate_synthetic_tunnel_runs(4, seed=2, include_padding=False)
        spikes = [
            TunnelSample(
                sample_id=f"SP-{i}",
                run_id="RUN-BAD",
                blade_seq=i,
                tap_id="tap-0",
                timestamp_ms=1000 + i,
                advance_ratio=0.7,
                cavitation_number=1.5,
                reynolds_e6=2.5,
                pitch_ratio=1.0,
                kt_measured=2.5,
                kq_measured=0.2,
                acoustic_db=150.0,
            )
            for i in range(4)
        ]
        norm = normalize_tunnel_samples("BAD", clean + spikes, pol)
        sol = solve_normal_equations(summarize_shard("bad", norm.samples, "v1.0-baseline"))
        policy = GatePolicy(policy_version="v1.0-baseline", revision=1, max_quarantine_ratio=0.35)
        decision = evaluate_vortex_gate("G4", norm.samples, sol, 0.0, policy, "v1.0-baseline")
        self.assertFalse(decision.allow_commit)
        self.assertEqual(decision.verdict, "REJECT_EXCESS_SPIKES")

    def test_low_sigma_tail_without_spikes_accepts_downweight(self) -> None:
        tail = TunnelSample(
            sample_id="TAIL-ONLY",
            run_id="RUN-T",
            blade_seq=0,
            tap_id="tap-0",
            timestamp_ms=1000,
            advance_ratio=0.72,
            cavitation_number=0.32,
            reynolds_e6=2.4,
            pitch_ratio=1.0,
            kt_measured=0.31,
            kq_measured=0.04,
            acoustic_db=104.0,
        )
        norm, sol = self._build_norm_and_sol([tail])
        policy = GatePolicy(policy_version="v1.0-baseline", revision=1)
        decision = evaluate_vortex_gate("G5", norm.samples, sol, 0.0, policy, "v1.0-baseline")
        self.assertTrue(decision.allow_commit)
        self.assertEqual(decision.verdict, "DOWNWEIGHT_TAIL")
        self.assertGreaterEqual(decision.tail_downweighted_count, 1)

    def test_empty_valid_samples_allows_no_op_commit(self) -> None:
        sol = solve_normal_equations(summarize_shard("empty", [], "v1.0-baseline"))
        policy = GatePolicy(policy_version="v1.0-baseline", revision=1)
        decision = evaluate_vortex_gate("G6", [], sol, 0.0, policy, "v1.0-baseline")
        self.assertTrue(decision.allow_commit)
        self.assertEqual(decision.verdict, "ACCEPT")
        self.assertEqual(decision.kept_count, 0)
