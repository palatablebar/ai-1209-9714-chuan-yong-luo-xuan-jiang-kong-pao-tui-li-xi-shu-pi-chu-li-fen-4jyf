# Architecture & Design (`prop_cav_reduce`)

## Domain Overview

Cavitation water tunnel experiments capture hydrodynamic measurements across varying advance ratios ($J$), cavitation numbers ($\sigma_n$), Reynolds numbers ($Re$), and blade pitch ratios ($P/D$) to estimate thrust ($K_T$) and torque ($K_Q$) regression models. Tunnel streams arrive across distributed pressure-tap shards, uneven micro-batches, and asynchronous run sequences.

`prop_cav_reduce` enforces deterministic numerical equivalence across batching layouts, shard boundaries, and sample permutations while isolating dead pressure-tap readings, padding slots, and out-of-window telemetry.

## Dependency Graph (Strict DAG)

```
tunnel_run_intake ──┐
                    ├──▶ cavitation_norm ──▶ blade_shard_sum ──▶ thrust_coeff_accum ──▶ vortex_outlier_gate
hydro_ckpt_wal ─────┘                                                                            │
       ▲                                                                                         │
       └─────────────────────────── coordinator & prop_parity_suite ◀────────────────────────────┘
```

All cross-package imports go through public package facades (`contracts.py`, `service.py`, `__init__.py`).

## Version & Checkpoint Propagation

1. `hydro_ckpt_wal` stores active tunnel operating-condition policy versions (`v1.0-baseline`, `v2.0-high-cav`, or custom registered policies) and monotonically increasing ledger revisions in SQLite WAL mode.
2. Downstream stages (`cavitation_norm`, `blade_shard_sum`, `thrust_coeff_accum`, `vortex_outlier_gate`) bind every intermediate artifact to the active `policy_version` and `revision`.
3. When a policy rollback or late batch retraction occurs in `hydro_ckpt_wal`, superseded batch commits and checkpoints are marked `FROZEN`, preventing stale accumulated gradients or outdated shard moments from contaminating subsequent updates.

## Numerical Consistency Strategy

- **Window & Mask Isolation**: Out-of-window runs (future timestamps or expired late runs) are rejected before feature extraction. Structural padding slots receive `valid_mask = 0` and zero contribution across normalization, moment reduction, and gradient steps.
- **High-Offset Stability**: Normalization and shard statistics use anchor-shifted centered deviations and high-precision parallel moment merging so large baseline offsets do not cancel significant digits.
- **Invariant Reduction**: Valid records are ordered by canonical tunnel key `(run_id, blade_seq, tap_id, sample_id)` and accumulated without local micro-batch averaging bias, ensuring single-item, micro-batch, full-batch, shuffled, and sharded runs converge to matching normal-equation solutions and gradient updates.
