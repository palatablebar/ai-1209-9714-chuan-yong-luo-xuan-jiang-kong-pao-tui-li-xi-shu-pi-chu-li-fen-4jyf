"""Five-way batch/shard/permutation parity suite and O(N) tracemalloc bench."""

import math
import random
import time
import tracemalloc
from typing import Sequence

from prop_cav_reduce.blade_shard_sum.service import (
    merge_shard_moments,
    solve_normal_equations,
    summarize_shard,
)
from prop_cav_reduce.cavitation_norm.contracts import NormPolicyConfig, NormalizedSample
from prop_cav_reduce.cavitation_norm.service import (
    compute_shifted_feature_stats,
    normalize_tunnel_samples,
)
from prop_cav_reduce.thrust_coeff_accum.contracts import AccumScheduleConfig
from prop_cav_reduce.thrust_coeff_accum.service import (
    accumulate_micro_batch_gradients,
    apply_accumulated_step,
    create_accumulator_state,
    merge_accumulator_states,
)
from prop_cav_reduce.tunnel_run_intake.contracts import TunnelSample, WindowGateConfig
from prop_cav_reduce.tunnel_run_intake.service import (
    build_padding_sample,
    slice_micro_batches,
)

from .contracts import (
    BenchMetrics,
    FiveWayParityReport,
    ParityModeResult,
)


def generate_synthetic_tunnel_runs(
    count: int,
    seed: int = 42,
    offset_bias: float = 0.0,
    include_padding: bool = True,
    include_sentinels: bool = False,
    base_ts_ms: int = 1_700_000_000_000,
) -> list[TunnelSample]:
    """Generate realistic synthetic cavitation water-tunnel runs."""
    rng = random.Random(seed)
    runs: list[TunnelSample] = []
    for idx in range(count):
        if include_padding and idx > 0 and idx % 11 == 0:
            runs.append(build_padding_sample("SYNTH", idx, base_ts_ms + count * 10))
            continue

        run_idx = idx // 12
        j_raw = 0.35 + 0.65 * ((idx % 17) / 16.0) + rng.uniform(-0.02, 0.02)
        sigma_raw = 0.35 + 2.6 * (((idx * 7) % 19) / 18.0) + rng.uniform(-0.03, 0.03)
        re6 = 1.8 + 2.4 * ((idx % 9) / 8.0)
        pitch = 0.90 + 0.30 * ((idx % 5) / 4.0)

        kt = (
            0.58
            - 0.36 * j_raw
            + 0.035 * sigma_raw
            - 0.08 * j_raw * j_raw
            + 0.025 * math.log1p(re6)
            + 0.11 * (pitch - 1.0)
            + rng.uniform(-0.004, 0.004)
        )
        kq = 0.072 - 0.042 * j_raw + 0.004 * sigma_raw + 0.015 * (pitch - 1.0)
        acoustic_db = 92.0 + max(0.0, (1.2 - sigma_raw) * 14.0) + rng.uniform(-1.5, 1.5)

        if include_sentinels and idx % 23 == 5:
            kt = -9999.0

        runs.append(
            TunnelSample(
                f"S-{idx:05d}", f"RUN-{run_idx:03d}", idx % 12, f"tap-{idx % 4}", base_ts_ms + idx * 10,
                j_raw + offset_bias, sigma_raw + (offset_bias * 0.5), re6, pitch, kt, kq, acoustic_db,
                False, "low_sigma_tail" if sigma_raw <= 0.45 else "subcavitating",
            )
        )
    return runs


def _run_batch_sliced_mode(
    mode: str,
    ordered_samples: Sequence[NormalizedSample],
    slice_size: int,
    policy_version: str,
    accum_cfg: AccumScheduleConfig,
    init_weights: Sequence[float] | None,
    init_bias: float,
) -> ParityModeResult:
    shards = []
    acc_state = create_accumulator_state(
        policy_version=policy_version,
        revision=accum_cfg.revision,
        feature_dim=7,
        weights=init_weights,
        bias=init_bias,
    )
    for idx in range(0, len(ordered_samples), slice_size):
        chunk = ordered_samples[idx : idx + slice_size]
        shards.append(summarize_shard(f"{mode}-{idx}", chunk, policy_version))
        acc_state = accumulate_micro_batch_gradients(acc_state, chunk, accum_cfg)

    merged = merge_shard_moments(shards, policy_version)
    solution = solve_normal_equations(merged, ridge_lambda=accum_cfg.ridge_lambda)
    step_res = apply_accumulated_step(acc_state, accum_cfg)
    return ParityModeResult(
        mode=mode,
        sample_count=merged.count,
        coefficients=solution.coefficients,
        intercept=solution.intercept,
        accum_weights=step_res.state.weights,
        accum_bias=step_res.state.bias,
        moment_digest=merged.canonical_digest,
    )


def _run_sharded_mode(
    ordered_samples: Sequence[NormalizedSample],
    num_shards: int,
    policy_version: str,
    accum_cfg: AccumScheduleConfig,
    init_weights: Sequence[float] | None,
    init_bias: float,
) -> ParityModeResult:
    total = len(ordered_samples)
    shard_bounds = [
        (i * total // num_shards, (i + 1) * total // num_shards)
        for i in range(max(1, num_shards))
    ]
    shard_moments = []
    shard_acc_states = []
    for idx, (lo, hi) in enumerate(shard_bounds):
        chunk = ordered_samples[lo:hi]
        shard_moments.append(summarize_shard(f"shard-{idx}", chunk, policy_version))
        st = create_accumulator_state(
            policy_version=policy_version,
            revision=accum_cfg.revision,
            feature_dim=7,
            weights=init_weights,
            bias=init_bias,
        )
        shard_acc_states.append(accumulate_micro_batch_gradients(st, chunk, accum_cfg))

    merged = merge_shard_moments(list(reversed(shard_moments)), policy_version)
    solution = solve_normal_equations(merged, ridge_lambda=accum_cfg.ridge_lambda)
    merged_acc = merge_accumulator_states(list(reversed(shard_acc_states)), accum_cfg)
    step_res = apply_accumulated_step(merged_acc, accum_cfg)
    return ParityModeResult(
        mode="sharded",
        sample_count=merged.count,
        coefficients=solution.coefficients,
        intercept=solution.intercept,
        accum_weights=step_res.state.weights,
        accum_bias=step_res.state.bias,
        moment_digest=merged.canonical_digest,
    )


def run_five_way_parity(
    samples: Sequence[TunnelSample],
    policy: NormPolicyConfig,
    accum_cfg: AccumScheduleConfig,
    micro_batch_size: int = 4,
    num_shards: int = 3,
    seed: int = 17,
    tolerance: float = 1e-10,
    init_weights: Sequence[float] | None = None,
    init_bias: float = 0.0,
) -> FiveWayParityReport:
    """Verify numerical parity across single, micro_batch, full_batch, shuffled, and sharded runs."""
    stats = compute_shifted_feature_stats(samples, policy)
    norm_batch = normalize_tunnel_samples("parity", samples, policy, stats=stats)
    norm_items = list(norm_batch.samples)

    single_res = _run_batch_sliced_mode(
        "single", norm_items, 1, policy.policy_version, accum_cfg, init_weights, init_bias
    )

    padded_items = list(norm_items)
    if padded_items and len(padded_items) % micro_batch_size != 0:
        pad_needed = micro_batch_size - (len(padded_items) % micro_batch_size)
        for p_idx in range(pad_needed):
            padded_items.append(
                NormalizedSample(
                    f"PAD-PAR-{p_idx}", "__pad__", p_idx, "pad-tap", policy.policy_version,
                    (1, "__pad__", p_idx, "pad-tap", f"PAD-PAR-{p_idx}"), (0.0,) * 7, (0.0,) * 7,
                    0.0, 0.0, 0.0, 0.0, 0, 0.0, "padding_slot",
                )
            )
    micro_res = _run_batch_sliced_mode(
        "micro_batch", padded_items, micro_batch_size, policy.policy_version, accum_cfg, init_weights, init_bias
    )
    full_res = _run_batch_sliced_mode(
        "full_batch", norm_items, max(1, len(norm_items)), policy.policy_version, accum_cfg, init_weights, init_bias
    )

    shuffled_items = list(norm_items)
    random.Random(seed).shuffle(shuffled_items)
    shuffled_res = _run_batch_sliced_mode(
        "shuffled", shuffled_items, micro_batch_size, policy.policy_version, accum_cfg, init_weights, init_bias
    )
    sharded_res = _run_sharded_mode(
        shuffled_items, num_shards, policy.policy_version, accum_cfg, init_weights, init_bias
    )

    modes = (single_res, micro_res, full_res, shuffled_res, sharded_res)
    ref = full_res
    max_coeff_diff = 0.0
    max_weight_diff = 0.0
    for mode_res in modes:
        c_diffs = [abs(a - b) for a, b in zip(mode_res.coefficients, ref.coefficients)]
        c_diffs.append(abs(mode_res.intercept - ref.intercept))
        w_diffs = [abs(a - b) for a, b in zip(mode_res.accum_weights, ref.accum_weights)]
        w_diffs.append(abs(mode_res.accum_bias - ref.accum_bias))
        if c_diffs:
            max_coeff_diff = max(max_coeff_diff, max(c_diffs))
        if w_diffs:
            max_weight_diff = max(max_weight_diff, max(w_diffs))

    passed = (max_coeff_diff <= tolerance) and (max_weight_diff <= tolerance)
    return FiveWayParityReport(
        policy_version=policy.policy_version,
        sample_count=ref.sample_count,
        modes=modes,
        max_coeff_diff=max_coeff_diff,
        max_weight_diff=max_weight_diff,
        passed=passed,
        tolerance=tolerance,
    )


def _execute_bench_pass(items: int, batch_size: int, seed: int) -> tuple[float, list[float], float]:
    base_ts = 1_700_000_000_000
    samples = generate_synthetic_tunnel_runs(items, seed=seed, include_padding=True, base_ts_ms=base_ts)
    win_cfg = WindowGateConfig(window_start_ms=base_ts, window_end_ms=base_ts + items * 10 + 100)
    policy = NormPolicyConfig(policy_version="v1.0-baseline", revision=1)
    accum_cfg = AccumScheduleConfig(policy_version="v1.0-baseline", revision=1)

    t0 = time.perf_counter()
    intake = slice_micro_batches("bench", samples, batch_size, win_cfg, pad_to_multiple=True)
    stats = compute_shifted_feature_stats(intake.accepted, policy)
    norm_batch = normalize_tunnel_samples("bench", intake.accepted, policy, stats=stats)

    slice_latencies: list[float] = []
    shards = []
    acc_state = create_accumulator_state("v1.0-baseline", 1, feature_dim=7)
    for idx in range(0, len(norm_batch.samples), batch_size):
        s0 = time.perf_counter()
        chunk = norm_batch.samples[idx : idx + batch_size]
        shards.append(summarize_shard(f"b-{idx}", chunk, "v1.0-baseline"))
        acc_state = accumulate_micro_batch_gradients(acc_state, chunk, accum_cfg)
        slice_latencies.append((time.perf_counter() - s0) * 1000.0)

    merged = merge_shard_moments(shards, "v1.0-baseline")
    sol = solve_normal_equations(merged, ridge_lambda=accum_cfg.ridge_lambda)
    apply_accumulated_step(acc_state, accum_cfg)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    full_sol = solve_normal_equations(
        summarize_shard("full", norm_batch.samples, "v1.0-baseline"),
        ridge_lambda=accum_cfg.ridge_lambda,
    )
    diff = max(
        [abs(a - b) for a, b in zip(sol.coefficients, full_sol.coefficients)]
        + [abs(sol.intercept - full_sol.intercept)]
    )
    return elapsed_ms, slice_latencies, diff


def run_linear_benchmark(items: int = 1500, batch_size: int = 50, seed: int = 42) -> BenchMetrics:
    """Measure throughput, P95 latency, tracemalloc peak memory, and O(N) scaling."""
    half_items = max(50, items // 2)
    half_ms, _, _ = _execute_bench_pass(half_items, batch_size, seed)
    full_ms, slice_latencies, parity_diff = _execute_bench_pass(items, batch_size, seed)

    tracemalloc.start()
    try:
        _execute_bench_pass(items, batch_size, seed)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    sorted_lats = sorted(slice_latencies) if slice_latencies else [0.0]
    p95_idx = min(len(sorted_lats) - 1, int(0.95 * len(sorted_lats)))
    p95_ms = sorted_lats[p95_idx]
    throughput = (items / (full_ms / 1000.0)) if full_ms > 0 else 0.0
    ratio_vs_half = (full_ms / half_ms) if half_ms > 0 else 1.0

    return BenchMetrics(
        items=items,
        batch_size=batch_size,
        elapsed_ms=round(full_ms, 3),
        throughput_items_per_sec=round(throughput, 2),
        p95_slice_ms=round(p95_ms, 4),
        peak_memory_kib=round(peak_bytes / 1024.0, 2),
        linear_ratio_vs_half=round(ratio_vs_half, 3),
        parity_diff=parity_diff,
    )
