"""End-to-end orchestration across tunnel intake, reduction, gating, and WAL."""

from dataclasses import asdict
from pathlib import Path
from typing import Any

from prop_cav_reduce.blade_shard_sum.service import (
    merge_shard_moments,
    solve_normal_equations,
    summarize_shard,
)
from prop_cav_reduce.cavitation_norm.contracts import NormPolicyConfig
from prop_cav_reduce.cavitation_norm.service import (
    compute_shifted_feature_stats,
    normalize_tunnel_samples,
)
from prop_cav_reduce.hydro_ckpt_wal.contracts import StalePolicyError
from prop_cav_reduce.hydro_ckpt_wal.service import HydroLedgerStore, compute_payload_digest
from prop_cav_reduce.prop_parity_suite.service import (
    generate_synthetic_tunnel_runs,
    run_five_way_parity,
)
from prop_cav_reduce.thrust_coeff_accum.contracts import AccumScheduleConfig
from prop_cav_reduce.thrust_coeff_accum.service import (
    accumulate_micro_batch_gradients,
    apply_accumulated_step,
    create_accumulator_state,
)
from prop_cav_reduce.tunnel_run_intake.contracts import TunnelSample, WindowGateConfig
from prop_cav_reduce.tunnel_run_intake.service import slice_micro_batches
from prop_cav_reduce.vortex_outlier_gate.contracts import GatePolicy
from prop_cav_reduce.vortex_outlier_gate.service import (
    apply_gate_weights,
    evaluate_vortex_gate,
)


class HydroCoordinator:
    """Coordinates versioned cavitation tunnel batch processing and WAL commits."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.ledger = HydroLedgerStore(db_path=db_path, feature_dim=7)

    def close(self) -> None:
        """Close the backing WAL ledger."""
        self.ledger.close()

    def process_batch(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Ingest, normalize, reduce, gate, and commit a cavitation tunnel batch."""
        batch_id = str(payload.get("batch_id", "")).strip()
        if not batch_id:
            raise ValueError("batch_id is required")
        raw_samples = payload.get("samples")
        if not isinstance(raw_samples, list) or not raw_samples:
            raise ValueError("samples must be a non-empty list")

        active_policy = self.ledger.get_active_policy()
        requested_version = str(payload.get("policy_version") or active_policy.policy_version)
        expected_revision = payload.get("expected_revision")
        if expected_revision is not None:
            expected_revision = int(expected_revision)

        if requested_version != active_policy.policy_version or active_policy.frozen:
            raise StalePolicyError(
                f"requested policy {requested_version} does not match active {active_policy.policy_version}"
            )

        micro_batch_size = int(payload.get("batch_size", 16))
        timestamps = [
            int(item["timestamp_ms"])
            for item in raw_samples
            if isinstance(item, dict) and "timestamp_ms" in item
        ]
        default_start = min(timestamps) if timestamps else 0
        default_end = max(timestamps) if timestamps else 0
        win_start = int(payload.get("window_start_ms", default_start))
        win_end = int(payload.get("window_end_ms", default_end))
        late_grace = int(payload.get("late_grace_ms", 2500))

        win_cfg = WindowGateConfig(
            window_start_ms=win_start,
            window_end_ms=win_end,
            late_grace_ms=late_grace,
        )
        intake = slice_micro_batches(
            batch_id=batch_id,
            raw_samples=raw_samples,
            micro_batch_size=micro_batch_size,
            window_cfg=win_cfg,
            pad_to_multiple=bool(payload.get("pad_to_multiple", False)),
        )

        norm_cfg = NormPolicyConfig(
            policy_version=active_policy.policy_version,
            revision=active_policy.revision,
            min_scale_floor=active_policy.scale_floor,
            is_frozen=active_policy.frozen,
        )
        stats = compute_shifted_feature_stats(intake.accepted, norm_cfg)
        norm_batch = normalize_tunnel_samples(batch_id, intake.accepted, norm_cfg, stats=stats)

        shards = []
        for idx in range(0, len(norm_batch.samples), micro_batch_size):
            chunk = norm_batch.samples[idx : idx + micro_batch_size]
            shards.append(summarize_shard(f"{batch_id}-sh-{idx}", chunk, active_policy.policy_version))
        merged_moments = merge_shard_moments(shards, active_policy.policy_version)
        initial_sol = solve_normal_equations(merged_moments, ridge_lambda=active_policy.ridge_lambda)

        full_moments = summarize_shard(f"{batch_id}-full", norm_batch.samples, active_policy.policy_version)
        full_sol = solve_normal_equations(full_moments, ridge_lambda=active_policy.ridge_lambda)
        parity_diff = max(
            [abs(a - b) for a, b in zip(initial_sol.coefficients, full_sol.coefficients)]
            + [abs(initial_sol.intercept - full_sol.intercept)]
        )

        gate_policy = GatePolicy(
            policy_version=active_policy.policy_version,
            revision=active_policy.revision,
            acoustic_spike_db=active_policy.acoustic_spike_db,
            is_frozen=active_policy.frozen,
        )
        gate_decision = evaluate_vortex_gate(
            batch_id=batch_id,
            samples=norm_batch.samples,
            solution=initial_sol,
            parity_diff=parity_diff,
            policy=gate_policy,
            active_policy_version=active_policy.policy_version,
        )
        if not gate_decision.allow_commit:
            raise StalePolicyError(f"gate blocked commit ({gate_decision.verdict}): {gate_decision.reason}")

        weighted_samples = apply_gate_weights(norm_batch.samples, gate_decision)
        clean_moments = summarize_shard(f"{batch_id}-clean", weighted_samples, active_policy.policy_version)
        clean_sol = solve_normal_equations(clean_moments, ridge_lambda=active_policy.ridge_lambda)

        ckpt = self.ledger.get_latest_checkpoint(active_policy.policy_version)
        accum_cfg = AccumScheduleConfig(
            policy_version=active_policy.policy_version,
            revision=active_policy.revision,
            base_lr=active_policy.base_lr,
            decay_rate=active_policy.decay_rate,
            ridge_lambda=active_policy.ridge_lambda,
            clip_norm=active_policy.clip_norm,
            is_frozen=active_policy.frozen,
        )
        acc_state = create_accumulator_state(
            policy_version=active_policy.policy_version,
            revision=active_policy.revision,
            feature_dim=7,
            weights=ckpt.weights,
            bias=ckpt.bias,
            step_index=ckpt.step_index,
        )
        for idx in range(0, len(weighted_samples), micro_batch_size):
            acc_state = accumulate_micro_batch_gradients(
                acc_state,
                weighted_samples[idx : idx + micro_batch_size],
                accum_cfg,
            )
        step_res = apply_accumulated_step(acc_state, accum_cfg)

        digest = compute_payload_digest({"batch_id": batch_id, "policy_version": requested_version, "samples": raw_samples})
        receipt = self.ledger.commit_batch(
            batch_id, digest, active_policy.policy_version, expected_revision,
            clean_moments.count, len(gate_decision.quarantined), parity_diff,
            step_res.state.step_index, step_res.state.weights, step_res.state.bias,
            clean_sol.coefficients, clean_sol.intercept, clean_moments.count,
        )
        return {
            "receipt": asdict(receipt),
            "intake": {
                "accepted_real": intake.accepted_real_count, "padding_slots": intake.padding_slots,
                "rejected_future": intake.rejected_future, "rejected_expired": intake.rejected_expired,
                "rejected_invalid_meta": intake.rejected_invalid_meta,
            },
            "isolation": {
                "sentinel_isolated": stats.sentinel_isolated, "non_finite_isolated": stats.non_finite_isolated,
                "quarantined_spikes": len(gate_decision.quarantined),
                "tail_downweighted": gate_decision.tail_downweighted_count, "verdict": gate_decision.verdict,
            },
            "solution": {
                "coefficients": list(clean_sol.coefficients), "intercept": clean_sol.intercept,
                "residual_rms": clean_sol.residual_rms, "parity_diff": parity_diff,
            },
            "state": self.ledger.get_state_summary(),
        }

    def rollback_policy(self, target_version: str, expected_revision: int | None = None) -> dict[str, Any]:
        """Roll back to target_version and return receipt plus updated state."""
        receipt = self.ledger.rollback_policy(target_version=target_version, expected_revision=expected_revision)
        return {
            "rollback": asdict(receipt),
            "state": self.ledger.get_state_summary(),
        }

    def run_demo(self) -> dict[str, Any]:
        """Execute an end-to-end multi-condition cavitation tunnel pipeline demo."""
        base_ts = 1_700_000_000_000
        samples = generate_synthetic_tunnel_runs(60, seed=2026, offset_bias=1.0e5, include_padding=True, include_sentinels=True, base_ts_ms=base_ts)
        samples.append(TunnelSample("FUTURE-999", "RUN-FUTURE", 0, "tap-0", base_ts + 99_999, 0.75, 1.2, 2.5, 1.0, 0.32, 0.045, 95.0))
        samples.append(TunnelSample("SPIKE-001", "RUN-SPIKE", 1, "tap-1", base_ts + 250, 0.65, 1.4, 2.5, 1.0, 3.95, 0.45, 148.0))
        result = self.process_batch({
            "batch_id": "DEMO-TUNNEL-001", "window_start_ms": base_ts, "window_end_ms": base_ts + 1000,
            "batch_size": 8, "pad_to_multiple": True, "samples": [asdict(item) for item in samples],
        })
        parity_samples = generate_synthetic_tunnel_runs(48, seed=77, offset_bias=1.0e7, include_padding=True)
        parity = run_five_way_parity(
            parity_samples, NormPolicyConfig("v1.0-baseline", 1), AccumScheduleConfig("v1.0-baseline", 1),
            micro_batch_size=5, num_shards=3,
        )
        result["five_way_parity"] = {
            "passed": parity.passed, "max_coeff_diff": parity.max_coeff_diff,
            "max_weight_diff": parity.max_weight_diff, "sample_count": parity.sample_count,
            "modes": [m.mode for m in parity.modes],
        }
        return result

    def run_fault_replay(self) -> dict[str, Any]:
        """Replay numerical, gating, concurrency, and rollback fault scenarios."""
        checks: dict[str, bool] = {}
        offset_samples = generate_synthetic_tunnel_runs(40, seed=11, offset_bias=1.0e7, include_padding=True)
        norm_cfg, accum_cfg = NormPolicyConfig("v1.0-baseline", 1), AccumScheduleConfig("v1.0-baseline", 1)
        parity_res = run_five_way_parity(offset_samples, norm_cfg, accum_cfg, micro_batch_size=4, num_shards=3)
        checks["offset_five_way_parity"] = parity_res.passed

        pad_only = [TunnelSample(f"PAD-{i}", "__pad__", i, "pad", 1000, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, is_padding=True) for i in range(4)]
        norm_pad = normalize_tunnel_samples("pad-replay", pad_only, norm_cfg)
        st = accumulate_micro_batch_gradients(create_accumulator_state("v1.0-baseline", 1, weights=[0.1] * 7, bias=0.2), norm_pad.samples, accum_cfg)
        step_pad = apply_accumulated_step(st, accum_cfg)
        checks["all_padding_zero_update"] = (not step_pad.applied) and step_pad.state.weights == (0.1,) * 7

        self.ledger.activate_policy("v2.0-high-cav")
        batch_payload = {
            "batch_id": "FAULT-V2-01", "policy_version": "v2.0-high-cav",
            "window_start_ms": 1_700_000_000_000, "window_end_ms": 1_700_000_005_000, "batch_size": 8,
            "samples": [asdict(s) for s in generate_synthetic_tunnel_runs(24, seed=33, include_padding=False)],
        }
        self.process_batch(batch_payload)
        rb = self.rollback_policy("v1.0-baseline")
        stale_blocked = False
        try:
            self.process_batch({**batch_payload, "batch_id": "FAULT-V2-STALE"})
        except StalePolicyError:
            stale_blocked = True
        checks["rollback_freezes_superseded"] = rb["rollback"]["frozen_batches"] >= 1 and stale_blocked
        return {
            "all_passed": all(checks.values()), "checks": checks,
            "parity_max_coeff_diff": parity_res.max_coeff_diff, "parity_max_weight_diff": parity_res.max_weight_diff,
        }
