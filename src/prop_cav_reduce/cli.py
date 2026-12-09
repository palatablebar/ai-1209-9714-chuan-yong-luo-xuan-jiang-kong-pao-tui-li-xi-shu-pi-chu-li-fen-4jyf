"""Command-line interface for prop_cav_reduce."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from typing import Sequence

from prop_cav_reduce.coordinator import HydroCoordinator
from prop_cav_reduce.http_api import create_server
from prop_cav_reduce.prop_parity_suite.service import run_linear_benchmark


def _default_db_path() -> str:
    explicit = os.environ.get("PROP_DB_PATH")
    if explicit:
        return explicit
    data_dir = os.environ.get("PROP_DATA_DIR")
    if data_dir:
        return str(Path(data_dir) / "hydro_ledger.sqlite3")
    return ":memory:"


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser with demo, bench, fault-replay, and serve."""
    parser = argparse.ArgumentParser(
        prog="prop_cav_reduce.cli",
        description="Marine propeller cavitation tunnel coefficient sharded reduction service",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run an end-to-end cavitation tunnel batch demo")
    demo_p.add_argument("--db-path", default=":memory:", help="SQLite WAL path or :memory:")

    bench_p = sub.add_parser("bench", help="Run linear O(N) scaling and tracemalloc benchmark")
    bench_p.add_argument("--items", type=int, default=1500, help="Total tunnel samples")
    bench_p.add_argument("--batch-size", type=int, default=50, help="Micro-batch size")
    bench_p.add_argument("--seed", type=int, default=42, help="Deterministic seed")

    replay_p = sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Replay numerical, padding, spike, and rollback fault scenarios",
    )
    replay_p.add_argument("--db-path", default=":memory:", help="SQLite WAL path or :memory:")

    recover_p = sub.add_parser(
        "recover",
        aliases=["recovery", "reconcile"],
        help="Replay the withdrawal incident and run recovery reconciliation (复原对账)",
    )
    recover_p.add_argument("--db-path", default=":memory:", help="SQLite WAL path or :memory:")
    recover_p.add_argument("--items", type=int, default=600, help="Healthy synthetic samples in the fixture")
    recover_p.add_argument("--seed", type=int, default=2026, help="Deterministic fixture seed")
    recover_p.add_argument(
        "--strategy", default="auto", choices=["auto", "full", "full_recompute", "staged", "staged_release"],
        help="Recovery strategy (default: system decides by cost/alert churn)",
    )
    recover_p.add_argument("--no-publish", action="store_true", help="Reconcile without promoting the release")

    rbench_p = sub.add_parser(
        "recover-bench",
        aliases=["recovery-bench"],
        help="Benchmark thousand-group recovery time/peak memory against the full-round baseline",
    )
    rbench_p.add_argument("--items", type=int, default=1000, help="Total healthy samples")
    rbench_p.add_argument("--batch-size", type=int, default=50, help="Micro-batch size")
    rbench_p.add_argument("--seed", type=int, default=42, help="Deterministic seed")

    serve_p = sub.add_parser("serve", help="Start the ThreadingHTTPServer API")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind address")
    serve_p.add_argument("--port", type=int, default=8000, help="Listen port")
    serve_p.add_argument("--db-path", default=None, help="SQLite WAL database path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the selected CLI subcommand and emit JSON diagnostics."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        coord = HydroCoordinator(db_path=args.db_path)
        try:
            output = coord.run_demo()
        finally:
            coord.close()
        print(json.dumps(output, indent=2, ensure_ascii=True))
        return 0

    if args.command == "bench":
        metrics = run_linear_benchmark(items=args.items, batch_size=args.batch_size, seed=args.seed)
        print(json.dumps(asdict(metrics), indent=2, ensure_ascii=True))
        return 0

    if args.command in {"fault-replay", "fuzz"}:
        coord = HydroCoordinator(db_path=args.db_path)
        try:
            output = coord.run_fault_replay()
        finally:
            coord.close()
        print(json.dumps(output, indent=2, ensure_ascii=True))
        return 0 if output.get("all_passed") else 1

    if args.command in {"recover", "recovery", "reconcile"}:
        coord = HydroCoordinator(db_path=args.db_path)
        try:
            output = coord.run_recovery_demo(
                items=args.items, seed=args.seed,
                strategy=args.strategy, auto_publish=not args.no_publish,
            )
        finally:
            coord.close()
        print(json.dumps(output, indent=2, ensure_ascii=True, default=str))
        report = output.get("reconciliation", {})
        ok = bool(report.get("parity_passed") and report.get("published"))
        return 0 if ok or args.no_publish else 1

    if args.command in {"recover-bench", "recovery-bench"}:
        from prop_cav_reduce.recovery_reconcile import run_recovery_benchmark_with_report

        metrics, report = run_recovery_benchmark_with_report(
            items=args.items, batch_size=args.batch_size, seed=args.seed
        )
        output = {
            "metrics": metrics.__dict__,
            "reconciliation": {
                "reconciliation_id": report.reconciliation_id,
                "strategy": report.strategy,
                "status": report.status,
                "published": report.published,
                "parity_passed": report.parity_passed,
                "shard_parity_diff": report.shard_parity_diff,
                "elapsed_ms": report.elapsed_ms,
                "accounted_samples": report.accounted_samples,
                "effective_samples": report.effective_samples,
                "exclusion_counts": report.exclusion_counts,
                "excluded_batch_ids": list(report.excluded_batch_ids),
                "gate_verdict": report.gate_verdict,
            },
        }
        print(json.dumps(output, indent=2, ensure_ascii=True))
        return 0 if metrics.within_baseline else 1

    if args.command == "serve":
        db_path = args.db_path or _default_db_path()
        coord = HydroCoordinator(db_path=db_path)
        server = create_server(args.host, args.port, coord)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return 0

    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
