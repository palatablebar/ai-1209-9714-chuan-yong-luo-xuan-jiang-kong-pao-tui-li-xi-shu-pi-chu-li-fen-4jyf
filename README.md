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
- `prop_parity_suite`: Five-way parity suite (`single`, `micro_batch`, `full_batch`, `shuffled`, `sharded`) and linear `tracemalloc` benchmark.

## Quickstart

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src python3 -m prop_cav_reduce.cli demo
PYTHONPATH=src python3 -m prop_cav_reduce.cli bench --items 1500 --batch-size 50
PYTHONPATH=src python3 -m prop_cav_reduce.cli fault-replay
PYTHONPATH=src python3 -m prop_cav_reduce.cli serve --host 0.0.0.0 --port 8000
```

## Docker Compose

```bash
docker compose up -d --build
curl -sf http://127.0.0.1:18403/healthz
```
