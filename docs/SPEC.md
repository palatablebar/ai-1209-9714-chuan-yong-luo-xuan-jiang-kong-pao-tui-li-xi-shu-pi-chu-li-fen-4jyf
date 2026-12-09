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
- `fault-replay` (alias `fuzz`): Replays adversarial boundary conditions (offset cancellation, zero-variance channels, all-padding micro-batches, future-window leakage, tip-vortex spikes vs. low-sigma cavitation tails, policy rollback, and late retraction).
- `serve --host 0.0.0.0 --port 8000`: Launches `ThreadingHTTPServer`.

## HTTP API Endpoints

| Method | Path | Purpose | Status Codes |
| --- | --- | --- | --- |
| `GET` | `/healthz` | Liveness and storage check | `200` |
| `GET` | `/routes` | Route inventory | `200` |
| `GET` | `/api/v1/hydro/state` | Active policy version, revision, and latest checkpoint | `200` |
| `POST` | `/api/v1/hydro/batches` | Ingest, reduce, gate, and commit a tunnel batch | `200`, `400`, `409`, `422` |
| `POST` | `/api/v1/hydro/policies/rollback` | Roll back active policy and freeze superseded state | `200`, `400`, `404`, `409` |
| `GET` | `/api/v1/hydro/audit` | Commit ledger, quarantined spikes, and frozen batches | `200` |
