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
                                  ▲
                                  └──────── recovery_reconcile (tombstones / exclusion account /
                                     shard-full parity / alerts / release planner / cost baseline)
```

All cross-package imports go through public package facades (`contracts.py`, `service.py`, `__init__.py`).

## Version & Checkpoint Propagation

1. `hydro_ckpt_wal` stores active tunnel operating-condition policy versions (`v1.0-baseline`, `v2.0-high-cav`, or custom registered policies) and monotonically increasing ledger revisions in SQLite WAL mode.
2. Downstream stages (`cavitation_norm`, `blade_shard_sum`, `thrust_coeff_accum`, `vortex_outlier_gate`) bind every intermediate artifact to the active `policy_version` and `revision`.
3. When a policy rollback or late batch retraction occurs in `hydro_ckpt_wal`, superseded batch commits and checkpoints are marked `FROZEN`, preventing stale accumulated gradients or outdated shard moments from contaminating subsequent updates.

## Recovery Reconciliation (复原对账)

The incident pattern is a blocked-hole batch withdrawal: the withdrawal cascades
`FROZEN` onto the healthy follow-on batches, so `get_latest_checkpoint` returns
the pre-withdrawal fit and the batch read interface regresses.
`recovery_reconcile` closes the loop without trusting the frozen incremental
checkpoints:

1. Every committed batch persists its exact raw payload and processing options
   (`batch_payloads`); withdrawals persist a `withdrawn_batches` tombstone and
   move the singleton `publication_state` to `DEGRADED`, raising a durable
   `BATCH_WITHDRAWN` alert in the same transaction.
2. The reconciler re-runs the deterministic intake → shifted normalization →
   vortex gate pipeline over payloads of the active policy only. Withdrawn
   batches are excluded by tombstone; dead taps/non-finite channels are masked;
   spikes are quarantined; padding stays zero-masked. Each exclusion is an
   `ExcludedRecord` with category and sample id, and each batch gets a
   `BatchAccount`.
3. Numerical equivalence is enforced between the canonical full-round moment
   reduction and the shard reduction whose arrival order is deterministically
   shuffled; the existing Decimal centered merge makes the two agree to
   ~`1e-16`. Promotion is atomic with the alert-board resolution and the
   `PUBLISHED` publication pointer to `ckpt-recon-<rid>`.
4. All ledger mutations take a process-wide `RLock` around `BEGIN IMMEDIATE`;
   alert rows share the transaction with revision advances. Concurrent replays
   of a withdrawn id all receive `BatchWithdrawnError` and each blocked attempt
   is counted as an alert; concurrent healthy replays hit the idempotent
   commit path. Rollback preserves tombstones.
5. The release planner is a deterministic cost/churn policy: a single full
   recompute is preferred in the thousand-sample budget regime (and whenever
   staged stage-alert churn would exceed the threshold); staged release is used
   only for larger volumes, emitting per-stage alerts and revisions before the
   same final parity gate. The recovery benchmark asserts O(N) time and
   `tracemalloc` peak within a configurable multiple of the like-for-like full
   recompute baseline at 1000 groups.

## Numerical Consistency Strategy

- **Window & Mask Isolation**: Out-of-window runs (future timestamps or expired late runs) are rejected before feature extraction. Structural padding slots receive `valid_mask = 0` and zero contribution across normalization, moment reduction, and gradient steps.
- **High-Offset Stability**: Normalization and shard statistics use anchor-shifted centered deviations and high-precision parallel moment merging so large baseline offsets do not cancel significant digits.
- **Invariant Reduction**: Valid records are ordered by canonical tunnel key `(run_id, blade_seq, tap_id, sample_id)` and accumulated without local micro-batch averaging bias, ensuring single-item, micro-batch, full-batch, shuffled, and sharded runs converge to matching normal-equation solutions and gradient updates.
