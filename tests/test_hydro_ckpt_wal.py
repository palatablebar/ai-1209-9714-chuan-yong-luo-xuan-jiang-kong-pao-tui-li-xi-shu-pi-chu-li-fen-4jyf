from pathlib import Path
import tempfile
import unittest

from prop_cav_reduce.hydro_ckpt_wal import (
    HydroLedgerStore,
    OptimisticLockError,
    PayloadConflictError,
    StalePolicyError,
    compute_payload_digest,
)


class TestHydroCkptWal(unittest.TestCase):
    def setUp(self) -> None:
        self.store = HydroLedgerStore(":memory:", feature_dim=7)

    def tearDown(self) -> None:
        self.store.close()

    def test_wal_file_mode_and_initial_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "ledger.sqlite3"
            disk_store = HydroLedgerStore(db_path, feature_dim=7)
            try:
                pol = disk_store.get_active_policy()
                self.assertEqual(pol.policy_version, "v1.0-baseline")
                self.assertEqual(pol.revision, 1)
                self.assertTrue(db_path.exists())
            finally:
                disk_store.close()

    def test_idempotent_replay_returns_deduplicated_without_advancing_revision(self) -> None:
        digest = compute_payload_digest({"batch": "B-IDEM"})
        first = self.store.commit_batch(
            batch_id="B-IDEM",
            payload_digest=digest,
            policy_version="v1.0-baseline",
            expected_revision=1,
            valid_count=12,
            quarantined_count=0,
            parity_diff=0.0,
            step_index=1,
            weights=(0.1,) * 7,
            bias=0.2,
            normal_coeffs=(0.3,) * 7,
            normal_intercept=0.4,
            sample_count=12,
        )
        self.assertFalse(first.deduplicated)
        self.assertEqual(first.revision, 2)

        replay = self.store.commit_batch(
            batch_id="B-IDEM",
            payload_digest=digest,
            policy_version="v1.0-baseline",
            expected_revision=1,
            valid_count=12,
            quarantined_count=0,
            parity_diff=0.0,
            step_index=1,
            weights=(0.1,) * 7,
            bias=0.2,
            normal_coeffs=(0.3,) * 7,
            normal_intercept=0.4,
            sample_count=12,
        )
        self.assertTrue(replay.deduplicated)
        self.assertEqual(replay.revision, 2)
        self.assertEqual(self.store.get_active_policy().revision, 2)

    def test_payload_conflict_on_reused_batch_id_raises(self) -> None:
        d1 = compute_payload_digest({"v": 1})
        d2 = compute_payload_digest({"v": 2})
        self.store.commit_batch(
            "B-CONF", d1, "v1.0-baseline", 1, 5, 0, 0.0, 1, (0.0,) * 7, 0.0, (0.0,) * 7, 0.0, 5
        )
        with self.assertRaises(PayloadConflictError):
            self.store.commit_batch(
                "B-CONF", d2, "v1.0-baseline", 2, 5, 0, 0.0, 2, (0.0,) * 7, 0.0, (0.0,) * 7, 0.0, 5
            )

    def test_optimistic_lock_rejects_stale_revision(self) -> None:
        d1 = compute_payload_digest({"b": 1})
        self.store.commit_batch(
            "B-1", d1, "v1.0-baseline", 1, 5, 0, 0.0, 1, (0.0,) * 7, 0.0, (0.0,) * 7, 0.0, 5
        )
        with self.assertRaises(OptimisticLockError):
            self.store.commit_batch(
                "B-2",
                compute_payload_digest({"b": 2}),
                "v1.0-baseline",
                1,
                5,
                0,
                0.0,
                2,
                (0.0,) * 7,
                0.0,
                (0.0,) * 7,
                0.0,
                5,
            )

    def test_rollback_freezes_superseded_batches_and_restores_checkpoint(self) -> None:
        self.store.commit_batch(
            "B-V1",
            compute_payload_digest({"v": 1}),
            "v1.0-baseline",
            1,
            10,
            0,
            0.0,
            1,
            (0.5,) * 7,
            0.1,
            (0.6,) * 7,
            0.2,
            10,
        )
        self.store.activate_policy("v2.0-high-cav", expected_revision=2)
        self.store.commit_batch(
            "B-V2",
            compute_payload_digest({"v": 2}),
            "v2.0-high-cav",
            3,
            10,
            0,
            0.0,
            2,
            (0.9,) * 7,
            0.8,
            (0.9,) * 7,
            0.8,
            10,
        )

        rb = self.store.rollback_policy("v1.0-baseline", expected_revision=4)
        self.assertEqual(rb.frozen_batches, 1)
        self.assertEqual(rb.frozen_checkpoints, 1)
        self.assertEqual(rb.restored_checkpoint_id, "ckpt-B-V1-r2")
        self.assertEqual(self.store.get_latest_checkpoint().weights, (0.5,) * 7)

        with self.assertRaises(StalePolicyError):
            self.store.commit_batch(
                "B-V2-STALE",
                compute_payload_digest({"v": 3}),
                "v2.0-high-cav",
                rb.new_revision,
                4,
                0,
                0.0,
                1,
                (0.1,) * 7,
                0.0,
                (0.1,) * 7,
                0.0,
                4,
            )

    def test_late_batch_retraction_freezes_dependent_checkpoints(self) -> None:
        self.store.commit_batch(
            "B-GOOD", compute_payload_digest({"g": 1}), "v1.0-baseline", 1, 8, 0, 0.0, 1, (0.2,) * 7, 0.1, (0.2,) * 7, 0.1, 8
        )
        self.store.commit_batch(
            "B-LATE", compute_payload_digest({"l": 2}), "v1.0-baseline", 2, 8, 0, 0.0, 2, (0.4,) * 7, 0.2, (0.4,) * 7, 0.2, 8
        )
        self.store.commit_batch(
            "B-DEP", compute_payload_digest({"d": 3}), "v1.0-baseline", 3, 8, 0, 0.0, 3, (0.7,) * 7, 0.3, (0.7,) * 7, 0.3, 8
        )
        ret = self.store.retract_late_batch("B-LATE", expected_revision=4)
        self.assertEqual(ret["frozen_checkpoints"], 2)
        self.assertEqual(ret["frozen_batches"], 1)
        self.assertEqual(ret["restored_checkpoint_id"], "ckpt-B-GOOD-r2")
        self.assertEqual(self.store.get_latest_checkpoint().weights, (0.2,) * 7)

    def test_audit_records_capture_commits_and_rollbacks(self) -> None:
        self.store.commit_batch(
            "B-AUD", compute_payload_digest({"a": 1}), "v1.0-baseline", 1, 6, 1, 1e-13, 1, (0.1,) * 7, 0.0, (0.1,) * 7, 0.0, 6
        )
        audit = self.store.list_audit_records()
        self.assertEqual(audit["batches"][0]["batch_id"], "B-AUD")
        self.assertTrue(any(e["event_type"] == "BATCH_COMMITTED" for e in audit["events"]))
