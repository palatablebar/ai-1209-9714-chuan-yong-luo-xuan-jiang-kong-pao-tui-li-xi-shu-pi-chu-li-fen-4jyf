> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# prop_cav_reduce

Marine propeller cavitation tunnel multi-condition thrust/torque coefficient (`Kt` / `Kq`) micro-batch sharded aggregation and permutation-invariant hydrodynamic regression service.

Implemented purely with Python 3.11 standard library (`sqlite3` WAL, `http.server.ThreadingHTTPServer`, `decimal`, `math`, `dataclasses`, `tracemalloc`, `unittest`).

## Subsystems (`src/prop_cav_reduce/`)

- `tunnel_run_intake`: Cavitation tunnel run ingestion, operating window gating, and deterministic micro-batch slicing.
- `cavitation_norm`: Hydrodynamic polynomial feature extraction, dead pressure-tap sentinel isolation, padding zero-masking, and shifted variance scaling.
- `blade_shard_sum`: Centered two-pass parallel moment merge and polynomial normal-equation shard reduction.
- `thrust_coeff_accum`: Hydrodynamic regression gradient accumulation, L2 norm clipping, and scheduled step decay.
- `vortex_outlier_gate`: Tip-vortex acoustic spike isolation, low-sigma cavitation tail preservation, parity verification, and commit gating.
- `hydro_ckpt_wal`: SQLite WAL operating-condition policy ledger, checkpoint snapshots, idempotent batch commits, optimistic locking, and rollback/retraction.
- `recovery_reconcile`: Recovery reconciliation (复原对账) after a blocked-hole batch withdrawal. Durable withdrawal tombstones that retries/rollback cannot resurrect; exclusion accounting for withdrawn batches, dead/blocked pressure taps (坏孔), and tip-vortex spikes (异常尖峰); out-of-order shard vs. canonical full-round fit parity; ledger-transactional alert board with concurrent-replay safety; autonomous `full_recompute` vs `staged_release` planning and publication promotion; thousand-group time/peak-memory baseline benchmark.
- `prop_parity_suite`: Five-way parity suite (`single`, `micro_batch`, `full_batch`, `shuffled`, `sharded`) and linear `tracemalloc` benchmark.

## Recovery reconciliation (复原对账)

When the water tunnel withdraws the blocked-hole batch, the retraction cascade
freezes the later healthy batches and the batch read path falls back to the
earlier checkpoint. `recovery_reconcile` rebuilds the authoritative thrust fit
from the durable per-batch payloads:

1. **Tombstones**: `POST /api/v1/hydro/recovery/withdraw` marks the batch
   `WITHDRAWN` and writes a `withdrawn_batches` tombstone in the same WAL
   transaction that freezes dependent batches/checkpoints and raises a
   `BATCH_WITHDRAWN` critical alert (publication → `DEGRADED`).
2. **Exclusion accounting**: withdrawn batches are skipped at the ledger layer;
   dead/blocked tap readings and non-finite channels are zero-masked by
   `cavitation_norm`; acoustic/residual spikes are quarantined by
   `vortex_outlier_gate`. None of the three classes enters the reconciled
   normal-equation account.
3. **Shard/full parity**: healthy samples are reduced both as one canonical
   full-round fit and as deliberately shuffled out-of-order shards (merged with
   the order-invariant Decimal moment merge). Promotion requires
   `shard_parity_diff <= 1e-9` and complete coverage of every non-withdrawn
   payload-bearing batch.
4. **Alerts with the ledger**: withdrawal, blocked replays, stage releases,
   parity failure, and publication all insert `alerts` rows inside the same
   SQLite transaction as the ledger revision change; a process-wide lock plus
   the WAL write lock make concurrent replay safe. Retrying a withdrawn batch
   returns `409 batch_withdrawn` and records `WITHDRAWN_REPLAY_BLOCKED`; policy
   rollback never removes tombstones or flips `WITHDRAWN` rows back.
5. **System-decided release**: the planner picks `full_recompute` when the
   healthy volume/estimate fits the time budget or staged alert churn would
   exceed the threshold; otherwise it runs `staged_release` (one
   ledger-aligned alert per stage) and only promotes the whole-round reconciled
   checkpoint after final parity. `GET /api/v1/hydro/recovery/state` exposes
   the publication state machine (`PUBLISHED → DEGRADED → RECONCILING →
   PUBLISHED`), alerts, tombstones, and past runs; `GET /api/v1/hydro/alerts`
   is the alert board.
6. **Baseline guard**: `recover-bench --items 1000` compares recovery
   elapsed/peak `tracemalloc` against the like-for-like full-round recompute
   baseline and exits non-zero when the ratios exceed the configured envelope
   (defaults 2.5× time, 1.8× memory; observed ~1.7× / ~1.4× at 1000 groups) or
   parity/publication fails.

## Quickstart

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src python3 -m prop_cav_reduce.cli demo
PYTHONPATH=src python3 -m prop_cav_reduce.cli bench --items 1500 --batch-size 50
PYTHONPATH=src python3 -m prop_cav_reduce.cli fault-replay
PYTHONPATH=src python3 -m prop_cav_reduce.cli recover --items 600
PYTHONPATH=src python3 -m prop_cav_reduce.cli recover-bench --items 1000 --batch-size 50
PYTHONPATH=src python3 -m prop_cav_reduce.cli serve --host 0.0.0.0 --port 8000
```

Recovery HTTP examples:

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/hydro/recovery/withdraw \
  -H 'Content-Type: application/json' \
  -d '{"batch_id":"BLOCKED-HOLE-BATCH","category":"blocked_hole_batch"}'
curl -s -X POST http://127.0.0.1:8000/api/v1/hydro/recovery/reconcile \
  -H 'Content-Type: application/json' -d '{"strategy":"auto"}'
curl -s http://127.0.0.1:8000/api/v1/hydro/alerts
```

## Docker Compose

```bash
docker compose up -d --build
curl -sf http://127.0.0.1:18403/healthz
```
