"""Tests for recovery reconciliation (复原对账), tombstones, alerts, and release."""

import io
import json
from contextlib import redirect_stdout
import concurrent.futures
import threading
import unittest

from prop_cav_reduce.cli import main as cli_main
from prop_cav_reduce.coordinator import HydroCoordinator
from prop_cav_reduce.hydro_ckpt_wal import (
    BatchWithdrawnError,
    HydroLedgerStore,
    compute_payload_digest,
)
from prop_cav_reduce.http_api import HydroApiRouter
from prop_cav_reduce.prop_parity_suite import generate_synthetic_tunnel_runs
from prop_cav_reduce.recovery_reconcile import (
    BatchInput,
    RecoveryPolicy,
    build_recovery_fixture,
    plan_recovery,
    reconcile_batches,
    run_recovery_benchmark,
)
from prop_cav_reduce.tunnel_run_intake.contracts import TunnelSample


class TestRecoveryEngine(unittest.TestCase):
    """Pure accounting engine: exclusions + shard/full parity + planner."""

    def _build_inputs(self, seed=5):
        healthy = generate_synthetic_tunnel_runs(30, seed=seed, include_padding=True)
        healthy.append(TunnelSample(
            "BAD-HOLE-X", "RUN-H", 1, "tap-blocked", 1_700_000_000_100,
            0.6, 1.1, 2.3, 1.0, -9999.0, 0.4, 95.0,
        ))
        healthy.append(TunnelSample(
            "SPIKE-X", "RUN-H", 2, "tap-1", 1_700_000_000_110,
            0.66, 1.5, 2.5, 1.0, 3.9, 0.44, 149.0,
        ))
        withdrawn = generate_synthetic_tunnel_runs(20, seed=seed + 9, include_padding=False)
        inputs = [
            BatchInput("B-HEALTHY", "COMMITTED", healthy, {"batch_size": 8,
                       "window_start_ms": 1_700_000_000_000, "window_end_ms": 1_700_000_060_000}),
            BatchInput("B-WITHDRAWN", "WITHDRAWN", withdrawn, {"batch_size": 8,
                       "window_start_ms": 1_700_000_000_000, "window_end_ms": 1_700_000_060_000}),
        ]
        return inputs

    def test_withdrawn_bad_holes_and_spikes_do_not_enter_account(self):
        report = reconcile_batches(
            reconciliation_id="REC-TEST-1",
            batches=self._build_inputs(),
            withdrawn_ids=frozenset({"B-WITHDRAWN"}),
            policy_version="v1.0-baseline",
            recovery_policy=RecoveryPolicy(),
        )
        self.assertEqual(report.status, "COMPLETED")
        self.assertTrue(report.parity_passed)
        self.assertLess(report.shard_parity_diff, 1e-9)
        self.assertEqual(report.excluded_batch_ids, ("B-WITHDRAWN",))
        self.assertEqual(report.exclusion_counts["withdrawn_batch"], 1)
        self.assertEqual(report.exclusion_counts["bad_tap_hole"], 1)
        self.assertEqual(report.exclusion_counts["abnormal_spike"], 1)
        self.assertIn("BAD-HOLE-X", {e.sample_id for e in report.exclusions
                                    if e.category == "bad_tap_hole"})
        self.assertIn("SPIKE-X", report.quarantined_spikes)
        self.assertIn("SPIKE-X", {e.sample_id for e in report.exclusions
                                 if e.category == "abnormal_spike"})
        # The withdrawn batch's 20 samples never reach the accounted total.
        self.assertEqual(report.accounted_samples, 32)  # 30 generated + 2 injected
        self.assertGreater(report.effective_samples, 0)
        # Every accounted batch has an account line.
        self.assertEqual({a.batch_id for a in report.accounts}, {"B-HEALTHY", "B-WITHDRAWN"})
        withdrawn_account = next(a for a in report.accounts if a.batch_id == "B-WITHDRAWN")
        self.assertFalse(withdrawn_account.included)

    def test_out_of_order_shuffled_shards_match_full_round_fit(self):
        inputs = self._build_inputs(seed=11)
        for shard_count, seed in ((3, 1), (5, 2), (1, 3)):
            policy = RecoveryPolicy(shard_count=shard_count, shard_shuffle_seed=seed,
                                    parity_tolerance=1e-10)
            report = reconcile_batches(
                reconciliation_id=f"REC-SHARD-{shard_count}",
                batches=inputs, withdrawn_ids=frozenset({"B-WITHDRAWN"}),
                recovery_policy=policy,
            )
            self.assertTrue(report.parity_passed, f"shard_count={shard_count}")
            self.assertLess(report.shard_parity_diff, 1e-10)
            self.assertEqual(len(report.shards), shard_count)
            # Arrival order is a permutation of shard indices (deliberately scrambled).
            orders = sorted(s.arrival_order for s in report.shards)
            self.assertEqual(orders, list(range(shard_count)))
            self.assertEqual(report.full_digest, report.shard_digest)

    def test_planner_chooses_full_for_thousand_group_baseline_regime(self):
        batches = [BatchInput(f"B{i}", "COMMITTED", [{} for _ in range(125)], {"batch_size": 50})
                   for i in range(8)]
        plan = plan_recovery(batches, frozenset(), RecoveryPolicy())
        self.assertEqual(plan.strategy, "full_recompute")
        self.assertEqual(plan.healthy_samples, 1000)

    def test_planner_chooses_staged_when_full_exceeds_budget(self):
        batches = [BatchInput(f"B{i}", "COMMITTED", [{} for _ in range(750)], {"batch_size": 50})
                   for i in range(4)]
        policy = RecoveryPolicy(full_recompute_max_samples=100, full_recompute_budget_ms=10.0,
                                 max_stage_alerts=100)
        plan = plan_recovery(batches, frozenset(), policy)
        self.assertEqual(plan.strategy, "staged_release")
        self.assertIn("budget", plan.reasons[0])

    def test_planner_prefers_full_when_staged_alert_churn_too_high(self):
        batches = [BatchInput(f"B{i}", "COMMITTED", [{} for _ in range(200)], {"batch_size": 8})
                   for i in range(6)]
        policy = RecoveryPolicy(max_stage_alerts=2)
        plan = plan_recovery(batches, frozenset(), policy)
        self.assertEqual(plan.strategy, "full_recompute")
        self.assertTrue(any("repeated alerts" in r for r in plan.reasons))


class TestWithdrawalTombstoneLedger(unittest.TestCase):
    def setUp(self):
        self.store = HydroLedgerStore(":memory:", feature_dim=7)

    def tearDown(self):
        self.store.close()

    def _commit(self, batch_id, rev, samples=None):
        self.store.commit_batch(
            batch_id, compute_payload_digest({"b": batch_id}), "v1.0-baseline", rev,
            10, 0, 0.0, 1, (0.1,) * 7, 0.0, (0.2,) * 7, 0.0, 10,
            raw_samples=samples if samples is not None else [{"sample_id": f"s-{batch_id}"}],
            options={"batch_size": 8},
        )

    def test_withdraw_cascade_tombstone_alerts_and_replay_block(self):
        self._commit("B1", 1)
        self._commit("B2", 2)
        self._commit("B3", 3)
        w = self.store.withdraw_batch("B2", reason="blocked hole", category="blocked_hole_batch")
        self.assertFalse(w["deduplicated"])
        self.assertEqual(w["frozen_batches"], 1)  # B3
        self.assertEqual(w["frozen_checkpoints"], 2)  # B2 + B3
        self.assertTrue(self.store.is_withdrawn("B2"))
        state = self.store.get_state_summary()
        self.assertEqual(state["publication"]["state"], "DEGRADED")
        self.assertEqual(state["alerts"]["critical_open"], 1)
        self.assertIn("BATCH_WITHDRAWN", state["alerts"]["open_codes"])
        # The read fit has rolled back to the batch before the withdrawal.
        self.assertEqual(self.store.get_latest_checkpoint().batch_id, "B1")

        with self.assertRaises(BatchWithdrawnError):
            self._commit("B2", 0)
        board = self.store.list_alerts()
        self.assertTrue(any(a["code"] == "WITHDRAWN_REPLAY_BLOCKED" for a in board["alerts"]))

        # Duplicate withdrawal is idempotent and does not bump again.
        w2 = self.store.withdraw_batch("B2")
        self.assertTrue(w2["deduplicated"])
        self.assertEqual(w2["new_revision"], w["new_revision"])
        self.assertEqual(len(self.store.list_withdrawn()), 1)

    def test_rollback_cannot_resurrect_tombstone(self):
        self._commit("B1", 1)
        self._commit("B2", 2)
        self.store.withdraw_batch("B2")
        self.store.activate_policy("v2.0-high-cav", expected_revision=4)
        self.store.commit_batch(
            "B-V2", compute_payload_digest({"v": 2}), "v2.0-high-cav", 5,
            5, 0, 0.0, 1, (0.9,) * 7, 0.8, (0.9,) * 7, 0.8, 5,
        )
        rb = self.store.rollback_policy("v1.0-baseline", expected_revision=6)
        self.assertTrue(self.store.is_withdrawn("B2"))
        batches = {b["batch_id"]: b["status"] for b in self.store.list_audit_records(limit=50)["batches"]}
        self.assertEqual(batches["B2"], "WITHDRAWN")
        self.assertGreaterEqual(rb.frozen_batches, 1)  # B-V2 frozen by policy rollback

    def test_concurrent_withdrawals_create_single_tombstone(self):
        self._commit("B-X", 1)
        results: list[dict] = []
        errors: list[Exception] = []

        def withdraw():
            try:
                results.append(self.store.withdraw_batch("B-X"))
            except Exception as exc:  # pragma: no cover - surfaced in assertion
                errors.append(exc)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda _: withdraw(), range(16)))
        self.assertFalse(errors, errors)
        self.assertEqual(len(self.store.list_withdrawn()), 1)
        revisions = {r["new_revision"] for r in results}
        self.assertEqual(len(revisions), 1)
        self.assertTrue(any(not r["deduplicated"] for r in results))


class TestCoordinatorRecoveryScenario(unittest.TestCase):
    def setUp(self):
        self.coord = HydroCoordinator(":memory:")
        self.fixture = build_recovery_fixture(
            coordinator=self.coord, items=240, batch_size=40, seed=101, num_batches=6,
        )

    def tearDown(self):
        self.coord.close()

    def test_incident_symptom_then_autonomous_reconcile_publishes(self):
        fx = self.fixture
        # The cascade left the fit reading the batch immediately before the
        # withdrawn blocked-hole batch (the earlier batch).
        self.assertEqual(fx["pre_recovery_batch_id"], f"TUNNEL-HEALTHY-{fx['cut_index']:03d}")
        state_before = self.coord.ledger.get_state_summary()
        self.assertEqual(state_before["publication"]["state"], "DEGRADED")
        self.assertGreaterEqual(state_before["alerts"]["critical_open"], 1)
        self.assertEqual(state_before["latest_checkpoint"]["batch_id"],
                         f"TUNNEL-HEALTHY-{fx['cut_index']:03d}")

        # Retrying the withdrawn batch through the batch API is blocked.
        w_payload = next(p for p in self.coord.ledger.list_batch_payloads()
                         if p["batch_id"] == fx["withdrawn_batch_id"])
        with self.assertRaises(BatchWithdrawnError):
            self.coord.process_batch({
                "batch_id": fx["withdrawn_batch_id"], "policy_version": "v1.0-baseline",
                "batch_size": w_payload["options"]["batch_size"],
                "window_start_ms": w_payload["options"]["window_start_ms"],
                "window_end_ms": w_payload["options"]["window_end_ms"],
                "samples": w_payload["samples"],
            })

        result = self.coord.reconcile_recovery(strategy="auto")
        report = result["report"]
        self.assertEqual(report["status"], "COMPLETED")
        self.assertTrue(report["parity_passed"])
        self.assertLess(report["shard_parity_diff"], 1e-9)
        self.assertTrue(report["published"])
        self.assertEqual(tuple(report["excluded_batch_ids"]), (fx["withdrawn_batch_id"],))
        self.assertEqual(report["exclusion_counts"]["withdrawn_batch"], 1)
        self.assertEqual(report["exclusion_counts"]["bad_tap_hole"], 1)
        self.assertEqual(report["exclusion_counts"]["abnormal_spike"], 1)
        exclusion_ids = {(e["category"], e["sample_id"]) for e in report["exclusions"]}
        self.assertIn(("bad_tap_hole", fx["injected_bad_hole_sample"]), exclusion_ids)
        self.assertIn("SPIKE-HEALTHY-001", report["quarantined_spikes"])
        self.assertIn(("abnormal_spike", fx["injected_spike_sample"]), exclusion_ids)

        state_after = result["state"]
        self.assertEqual(state_after["publication"]["state"], "PUBLISHED")
        self.assertTrue(state_after["latest_checkpoint"]["checkpoint_id"].startswith("ckpt-recon-"))
        self.assertEqual(state_after["latest_checkpoint"]["normal_coeffs"],
                         list(report["full_coefficients"]))
        self.assertEqual(state_after["alerts"]["open_total"], 0)
        # All healthy batches (including cascade-frozen follow-ons) are reconciled.
        self.assertEqual(state_after["batch_status_counts"].get("RECONCILED"),
                         len(fx["healthy_batch_ids"]))
        self.assertEqual(state_after["batch_status_counts"].get("WITHDRAWN"), 1)

    def test_rollback_after_recovery_keeps_tombstone_and_account_stable(self):
        first = self.coord.reconcile_recovery()["report"]
        self.assertTrue(first["published"])
        self.coord.rollback_policy("v1.0-baseline")
        self.assertTrue(self.coord.ledger.is_withdrawn(self.fixture["withdrawn_batch_id"]))
        second = self.coord.reconcile_recovery(strategy="full")["report"]
        self.assertTrue(second["published"])
        self.assertIn(self.fixture["withdrawn_batch_id"], second["excluded_batch_ids"])
        max_diff = max(abs(a - b) for a, b in zip(first["full_coefficients"], second["full_coefficients"]))
        self.assertLess(max_diff, 1e-12)

    def test_staged_release_updates_alerts_and_ledger_per_stage(self):
        policy = RecoveryPolicy(max_stage_alerts=100)
        report = self.coord.recovery.reconcile(strategy="staged", recovery_policy=policy)
        self.assertTrue(report.published)
        self.assertTrue(report.parity_passed)
        self.assertEqual(len(report.stage_events), len(self.fixture["healthy_batch_ids"]))
        codes = [e["alert_code"] for e in report.stage_events]
        self.assertTrue(any(c.startswith("STAGE_") for c in codes))
        stages = self.coord.ledger.list_recovery_stages(report.reconciliation_id)
        self.assertEqual(len(stages), len(self.fixture["healthy_batch_ids"]))
        revisions = [s["revision"] for s in stages]
        self.assertEqual(revisions, sorted(revisions))
        self.assertGreater(revisions[-1], revisions[0])
        board = self.coord.ledger.list_alerts(limit=200)
        self.assertTrue(any(a["code"].startswith("STAGE_") for a in board["alerts"]))

    def test_concurrent_replay_keeps_ledger_and_alerts_consistent(self):
        fx = self.fixture
        w_payload = next(p for p in self.coord.ledger.list_batch_payloads()
                         if p["batch_id"] == fx["withdrawn_batch_id"])
        good_id = fx["healthy_batch_ids"][0]
        g_payload = next(p for p in self.coord.ledger.list_batch_payloads() if p["batch_id"] == good_id)
        unexpected: list[Exception] = []
        blocked = {"n": 0}
        dedup = {"n": 0}
        lock = threading.Lock()

        def replay(i):
            try:
                if i % 2 == 0:
                    payload = w_payload
                    self.coord.process_batch({
                        "batch_id": fx["withdrawn_batch_id"], "policy_version": "v1.0-baseline",
                        "batch_size": payload["options"]["batch_size"],
                        "window_start_ms": payload["options"]["window_start_ms"],
                        "window_end_ms": payload["options"]["window_end_ms"],
                        "samples": payload["samples"],
                    })
                else:
                    payload = g_payload
                    result = self.coord.process_batch({
                        "batch_id": good_id, "policy_version": "v1.0-baseline",
                        "batch_size": payload["options"]["batch_size"],
                        "window_start_ms": payload["options"]["window_start_ms"],
                        "window_end_ms": payload["options"]["window_end_ms"],
                        "samples": payload["samples"],
                    })
                    with lock:
                        if result["receipt"]["deduplicated"]:
                            dedup["n"] += 1
            except BatchWithdrawnError:
                with lock:
                    blocked["n"] += 1
            except Exception as exc:  # pragma: no cover - failure path
                with lock:
                    unexpected.append(exc)

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            list(pool.map(replay, range(24)))
        self.assertFalse(unexpected, [repr(e) for e in unexpected])
        self.assertEqual(blocked["n"], 12)
        self.assertEqual(dedup["n"], 12)
        self.assertEqual(len(self.coord.ledger.list_withdrawn()), 1)
        blocked_alerts = [a for a in self.coord.ledger.list_alerts(limit=300)["alerts"]
                          if a["code"] == "WITHDRAWN_REPLAY_BLOCKED"]
        self.assertEqual(len(blocked_alerts), 12)
        final = self.coord.reconcile_recovery()["report"]
        self.assertTrue(final["published"])
        self.assertTrue(final["parity_passed"])


class TestRecoveryHttpAndCli(unittest.TestCase):
    def setUp(self):
        self.coord = HydroCoordinator(":memory:")
        self.router = HydroApiRouter(self.coord)
        build_recovery_fixture(coordinator=self.coord, items=160, batch_size=20, seed=202, num_batches=4)

    def tearDown(self):
        self.coord.close()

    def test_recovery_http_endpoints_and_withdrawn_replay_409(self):
        status, state = self.router.dispatch("GET", "/api/v1/hydro/recovery/state")
        self.assertEqual(status, 200)
        self.assertIn("publication", state)

        status, alerts = self.router.dispatch("GET", "/api/v1/hydro/alerts?status=OPEN&limit=50")
        self.assertEqual(status, 200)
        self.assertGreaterEqual(alerts["open_total"], 1)

        raw = json.dumps({"strategy": "auto", "auto_publish": True}).encode("utf-8")
        status, body = self.router.dispatch("POST", "/api/v1/hydro/recovery/reconcile", raw)
        self.assertEqual(status, 200, body)
        self.assertTrue(body["report"]["published"])
        self.assertTrue(body["report"]["parity_passed"])

        # Idempotent withdrawal over HTTP stays 200.
        wb = "WITHDRAWN-BLOCKED-001"
        raw_w = json.dumps({"batch_id": wb, "reason": "again"}).encode("utf-8")
        status, wbody = self.router.dispatch("POST", "/api/v1/hydro/recovery/withdraw", raw_w)
        self.assertEqual(status, 200, wbody)
        self.assertTrue(wbody["withdrawal"]["deduplicated"])

        # Path-parameter withdrawal alias also routes.
        status, _ = self.router.dispatch("POST", f"/api/v1/hydro/batches/{wb}/withdraw", b"{}")
        self.assertEqual(status, 200)

        # Replaying the withdrawn batch through the batches endpoint -> 409.
        payload = next(p for p in self.coord.ledger.list_batch_payloads() if p["batch_id"] == wb)
        batch_raw = json.dumps({
            "batch_id": wb, "policy_version": "v1.0-baseline",
            "batch_size": payload["options"]["batch_size"],
            "window_start_ms": payload["options"]["window_start_ms"],
            "window_end_ms": payload["options"]["window_end_ms"],
            "samples": payload["samples"],
        }).encode("utf-8")
        status, err = self.router.dispatch("POST", "/api/v1/hydro/batches", batch_raw)
        self.assertEqual(status, 409)
        self.assertTrue(err.get("withdrawn"))

        # Audit endpoint still lists the withdrawal/reconciliation trail.
        status, audit = self.router.dispatch("GET", "/api/v1/hydro/audit")
        self.assertEqual(status, 200)
        self.assertTrue(any(e["event_type"] == "BATCH_WITHDRAWN" for e in audit["events"]))
        self.assertTrue(any(e["event_type"] == "RECONCILIATION_APPLIED" for e in audit["events"]))

    def test_cli_recover_command(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["recover", "--items", "120", "--seed", "7"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out["reconciliation"]["published"])
        self.assertTrue(out["reconciliation"]["parity_passed"])
        self.assertIn("WITHDRAWN-BLOCKED-001", out["reconciliation"]["excluded_batch_ids"])

    def test_cli_recover_bench_holds_baseline(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["recover-bench", "--items", "240", "--batch-size", "30"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out["metrics"]["within_baseline"])
        self.assertLess(out["metrics"]["parity_diff"], 1e-8)
        self.assertLessEqual(out["metrics"]["time_ratio"], out["metrics"]["time_limit_ratio"])
        self.assertLessEqual(out["metrics"]["memory_ratio"], out["metrics"]["memory_limit_ratio"])

    def test_benchmark_helper_contract(self):
        metrics = run_recovery_benchmark(items=240, batch_size=30, seed=55)
        self.assertTrue(metrics.within_baseline)
        self.assertGreater(metrics.recovery_elapsed_ms, 0.0)
        self.assertGreater(metrics.baseline_elapsed_ms, 0.0)
        self.assertGreater(metrics.recovery_peak_kib, 0.0)
        self.assertEqual(metrics.excluded_withdrawn_batches, 1)
        self.assertGreaterEqual(metrics.excluded_bad_holes, 1)
        self.assertGreaterEqual(metrics.excluded_spikes, 1)


if __name__ == "__main__":
    unittest.main()
