# Interface & Data Specification (`prop_cav_reduce`)

## Hydrodynamic Sample Schema

Each cavitation tunnel observation contains:

| Field | Type | Description |
| --- | --- | --- |
| `sample_id` | `str` | Unique tap measurement identifier |
| `run_id` | `str` | Cavitation tunnel run identifier |
| `blade_seq` | `int` | Blade passage sequence index |
| `tap_id` | `str` | Pressure tap channel identifier |
| `timestamp_ms` | `int` | Acquisition timestamp in epoch milliseconds |
| `advance_ratio` | `float` | Advance coefficient $J$ |
| `cavitation_number` | `float` | Tunnel cavitation number $\sigma_n$ |
| `reynolds_e6` | `float` | Reynolds number scaled by $10^6$ |
| `pitch_ratio` | `float` | Propeller pitch-to-diameter ratio $P/D$ |
| `kt_measured` | `float` | Measured thrust coefficient $K_T$ |
| `kq_measured` | `float` | Measured torque coefficient $K_Q$ |
| `acoustic_db` | `float` | Tip-vortex acoustic emission level (dB) |
| `is_padding` | `bool` | Structural micro-batch alignment slot marker |

Polynomial feature vector $\phi$:
`[advance_ratio, cavitation_number, J^2, sigma_n^2, J * sigma_n, log1p(reynolds_e6), pitch_ratio]`.

## CLI Commands (`python3 -m prop_cav_reduce.cli`)

- `demo`: Runs an end-to-end cavitation tunnel batch demonstration with dead-tap isolation, padding masking, acoustic spike gating, SQLite WAL commit, and five-way parity diagnostics.
- `bench --items 1500 --batch-size 50`: Benchmarks linear scaling and `tracemalloc` peak memory across `N/2` and `N` samples.
- `fault-replay` (alias `fuzz`): Replays adversarial boundary conditions (offset cancellation, zero-variance channels, all-padding micro-batches, future-window leakage, tip-vortex spikes vs. low-sigma cavitation tails, policy rollback, late retraction, blocked-hole withdrawal, concurrent replay, and recovery reconciliation).
- `recover` (aliases `recovery`, `reconcile`) `--items 600 [--strategy auto|full|staged] [--no-publish]`: Builds the withdrawal-incident fixture and runs 复原对账; prints the reconciliation report, exclusion accounting, parity diff, alert timeline, and published state.
- `recover-bench` (alias `recovery-bench`) `--items 1000 --batch-size 50`: Measures thousand-group recovery elapsed time and `tracemalloc` peak memory against the like-for-like full-round recompute baseline, with ratios and `within_baseline` verdict.
- `serve --host 0.0.0.0 --port 8000`: Launches `ThreadingHTTPServer`.

## HTTP API Endpoints

| Method | Path | Purpose | Status Codes |
| --- | --- | --- | --- |
| `GET` | `/healthz` | Liveness and storage check | `200` |
| `GET` | `/routes` | Route inventory | `200` |
| `GET` | `/api/v1/hydro/state` | Active policy version, revision, latest checkpoint, publication state, and alert counters | `200` |
| `POST` | `/api/v1/hydro/batches` | Ingest, reduce, gate, and commit a tunnel batch | `200`, `400`, `409`, `422` |
| `POST` | `/api/v1/hydro/policies/rollback` | Roll back active policy and freeze superseded state | `200`, `400`, `404`, `409` |
| `GET` | `/api/v1/hydro/audit` | Commit ledger, quarantined spikes, and frozen batches | `200` |
| `POST` | `/api/v1/hydro/recovery/withdraw` (alias `/api/v1/hydro/batches/withdraw`, `/api/v1/hydro/batches/{id}/withdraw`) | Plant a durable withdrawal tombstone; cascade-freeze dependents; raise critical alert; degrade publication | `200`, `400`, `404`, `409` |
| `POST` | `/api/v1/hydro/recovery/reconcile` (alias `/api/v1/hydro/reconcile`) | Run recovery reconciliation with `strategy=auto|full|staged`; promote the verified whole-round fit when parity/coverage pass | `200`, `400`, `409`, `422` |
| `GET` | `/api/v1/hydro/recovery/state` (alias `/api/v1/hydro/recovery`) | Publication state machine, alert summary, withdrawal tombstones, and reconciliation runs | `200` |
| `GET` | `/api/v1/hydro/alerts` (alias `/api/v1/hydro/recovery/alerts`) | Durable alert board (`?status=OPEN&limit=100`) | `200` |

## Recovery Reconciliation Semantics (`recovery_reconcile`)

- **Tombstone immutability**: `withdrawn_batches` rows are the durable record of a
  withdrawal. `commit_batch` checks the tombstone (and `WITHDRAWN`/`RETRACTED`
  commit status) before the idempotent replay branch; a blocked retry is recorded
  as `WITHDRAWN_REPLAY_BLOCKED` alert+audit in the same transaction and raises
  `BatchWithdrawnError` (HTTP `409 {"error":"batch_withdrawn"}`). Policy
  rollback only freezes `COMMITTED` rows of other policy versions and never
  deletes tombstones or restores `WITHDRAWN` checkpoints.
- **Exclusion classes**: `withdrawn_batch` (whole batch skipped from its stored
  raw payload), `bad_tap_hole`/`non_finite_reading` (normalization masks),
  `abnormal_spike` (vortex gate quarantine), plus `window_rejected`,
  `invalid_metadata`, and `padding_slot` accounting lines. Reconciliation uses
  the stored per-batch raw payloads (`batch_payloads`) and the batch's original
  window/micro-batch options.
- **Parity contract**: the reconciled weighted samples are reduced once as a
  canonical full-round shard (`<rid>-full-round`) and once through the stored
  micro-batch layout with shard arrival order deterministically shuffled
  (`RecoveryPolicy.shard_shuffle_seed`; `shard_count>0` forces an explicit
  out-of-order partition). The merged Decimal moments solve the same ridge
  normal equations; `parity_passed` requires max coefficient/intercept drift
  `<= RecoveryPolicy.parity_tolerance` (default `1e-9`; observed ~`1e-16`).
- **Publication gate**: `complete_reconciliation(..., publish=True)` inserts the
  `ckpt-recon-<rid>` `ACTIVE` checkpoint (which becomes the
  `get_latest_checkpoint` read by the batch/state interfaces), marks covered
  healthy batches `RECONCILED`, resolves open withdrawal/recovery alerts, and
  sets `publication_state=PUBLISHED` in one transaction. Failed parity/coverage
  leaves publication `DEGRADED` and raises a `RECONCILIATION_PARITY_FAILED`
  critical alert without promoting.
- **Release decision**: `plan_recovery` chooses `full_recompute` when healthy
  sample count is within `full_recompute_max_samples` (default 1000) and the
  cost estimate is within `full_recompute_budget_ms`, or when staged stage
  count would exceed `max_stage_alerts` (avoiding repeated warnings); it chooses
  `staged_release` only when the full estimate exceeds the budget and at least
  `min_staged_batches` batches exist. Staged execution emits one
  `STAGE_RELEASED`/`STAGE_PARTIAL_FIT`/`STAGE_TAIL_DOWNWEIGHT` alert per batch
  with a revision bump (`recovery_stage_events`), then runs the same global
  parity gate before promotion.
- **Concurrency**: `HydroLedgerStore` serializes transactions with a re-entrant
  lock and `BEGIN IMMEDIATE`; `RecoveryReconciler` additionally holds a
  process-wide run lock. Alert rows and ledger revision changes commit
  atomically, so concurrent replay cannot lose alerts, double-insert
  tombstones, or resurrect withdrawn batches.
- **Cost baseline**: `run_recovery_benchmark(items=1000)` measures best-of-two
  untraced elapsed for recovery vs `baseline_full_recompute` over the same
  accounted healthy samples and separate `tracemalloc` peak passes;
  `within_baseline` requires parity/publication success and ratios within
  `bench_time_ratio_limit` (2.5) / `bench_memory_ratio_limit` (1.8).
