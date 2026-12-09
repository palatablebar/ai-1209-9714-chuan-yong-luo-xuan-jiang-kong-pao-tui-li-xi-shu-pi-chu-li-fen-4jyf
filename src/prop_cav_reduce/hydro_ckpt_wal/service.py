"""SQLite WAL ledger for tunnel operating-condition policies and checkpoints."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any

from .contracts import (
    CheckpointSnapshot,
    CommitReceipt,
    LedgerError,
    OptimisticLockError,
    PayloadConflictError,
    PolicyVersionRecord,
    RollbackReceipt,
    StalePolicyError,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_payload_digest(payload: Any) -> str:
    """Compute a deterministic SHA-256 hex digest for idempotent batch tracking."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class HydroLedgerStore:
    """Transactional SQLite WAL store for hydrodynamic policies and checkpoints."""

    def __init__(self, db_path: str | Path = ":memory:", feature_dim: int = 7) -> None:
        self.db_path = str(db_path)
        self.feature_dim = feature_dim
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._init_schema()
        self._seed_defaults()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS policy_versions (
                policy_version TEXT PRIMARY KEY, revision INTEGER NOT NULL,
                scale_floor REAL NOT NULL, ridge_lambda REAL NOT NULL,
                base_lr REAL NOT NULL, decay_rate REAL NOT NULL,
                clip_norm REAL NOT NULL, acoustic_spike_db REAL NOT NULL,
                is_active INTEGER NOT NULL, frozen INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS ledger_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                active_version TEXT NOT NULL, revision INTEGER NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS batch_commits (
                batch_id TEXT PRIMARY KEY, payload_digest TEXT NOT NULL,
                policy_version TEXT NOT NULL, revision INTEGER NOT NULL,
                valid_count INTEGER NOT NULL, quarantined_count INTEGER NOT NULL,
                parity_diff REAL NOT NULL, status TEXT NOT NULL,
                checkpoint_id TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS checkpoints (
                checkpoint_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL,
                policy_version TEXT NOT NULL, revision INTEGER NOT NULL,
                step_index INTEGER NOT NULL, weights_json TEXT NOT NULL,
                bias REAL NOT NULL, normal_coeffs_json TEXT NOT NULL,
                normal_intercept REAL NOT NULL, sample_count INTEGER NOT NULL,
                status TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS audit_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL,
                policy_version TEXT NOT NULL, revision INTEGER NOT NULL,
                batch_id TEXT NOT NULL, detail_json TEXT NOT NULL, created_at TEXT NOT NULL
            );
            """
        )

    def _audit(self, event_type: str, policy_version: str, revision: int, batch_id: str, detail: dict[str, Any], now: str) -> None:
        self._conn.execute(
            "INSERT INTO audit_events (event_type, policy_version, revision, batch_id, detail_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (event_type, policy_version, revision, batch_id, json.dumps(detail), now),
        )

    def _seed_defaults(self) -> None:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            if self._conn.execute("SELECT 1 FROM ledger_state WHERE id = 1").fetchone() is not None:
                self._conn.execute("COMMIT")
                return
            now, zeros = _utc_now(), json.dumps([0.0] * self.feature_dim)
            self._conn.execute("INSERT INTO policy_versions VALUES (?, 1, 1e-6, 1e-4, 0.08, 0.96, 5.0, 132.0, 1, 0, ?)", ("v1.0-baseline", now))
            self._conn.execute("INSERT INTO policy_versions VALUES (?, 1, 1e-6, 5e-4, 0.06, 0.94, 4.0, 128.0, 0, 0, ?)", ("v2.0-high-cav", now))
            self._conn.execute("INSERT INTO ledger_state VALUES (1, 'v1.0-baseline', 1, ?)", (now,))
            self._conn.execute("INSERT INTO checkpoints VALUES ('ckpt-init-v1', 'INIT', 'v1.0-baseline', 1, 0, ?, 0.0, ?, 0.0, 0, 'ACTIVE', ?)", (zeros, zeros, now))
            self._audit("LEDGER_INIT", "v1.0-baseline", 1, "INIT", {"seeded": True}, now)
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def get_active_policy(self) -> PolicyVersionRecord:
        """Return the currently active operating-condition policy record."""
        state = self._conn.execute("SELECT active_version, revision FROM ledger_state WHERE id = 1").fetchone()
        row = self._conn.execute("SELECT * FROM policy_versions WHERE policy_version = ?", (state["active_version"],)).fetchone()
        return PolicyVersionRecord(
            row["policy_version"], int(state["revision"]), float(row["scale_floor"]), float(row["ridge_lambda"]),
            float(row["base_lr"]), float(row["decay_rate"]), float(row["clip_norm"]), float(row["acoustic_spike_db"]),
            bool(row["is_active"]), bool(row["frozen"]),
        )

    def get_latest_checkpoint(self, policy_version: str | None = None) -> CheckpointSnapshot:
        """Return the latest non-frozen checkpoint for the active or specified policy."""
        pol_ver = policy_version or self.get_active_policy().policy_version
        row = self._conn.execute(
            "SELECT * FROM checkpoints WHERE policy_version = ? AND status = 'ACTIVE' ORDER BY revision DESC, step_index DESC LIMIT 1",
            (pol_ver,),
        ).fetchone()
        if row is None:
            zeros = (0.0,) * self.feature_dim
            return CheckpointSnapshot(
                f"ckpt-clean-{pol_ver}", "CLEAN", pol_ver, self.get_active_policy().revision,
                0, zeros, 0.0, zeros, 0.0, 0, "ACTIVE",
            )
        return CheckpointSnapshot(
            row["checkpoint_id"], row["batch_id"], row["policy_version"], int(row["revision"]), int(row["step_index"]),
            tuple(json.loads(row["weights_json"])), float(row["bias"]),
            tuple(json.loads(row["normal_coeffs_json"])), float(row["normal_intercept"]), int(row["sample_count"]), row["status"],
        )

    def _require_revision(self, expected_revision: int | None) -> tuple[str, int]:
        state = self._conn.execute("SELECT active_version, revision FROM ledger_state WHERE id = 1").fetchone()
        cur_rev = int(state["revision"])
        if expected_revision is not None and expected_revision != cur_rev:
            raise OptimisticLockError(f"expected revision {expected_revision}, active revision is {cur_rev}")
        return state["active_version"], cur_rev

    def activate_policy(
        self, policy_version: str, expected_revision: int | None = None,
        ridge_lambda: float = 1e-4, base_lr: float = 0.08, decay_rate: float = 0.96,
        clip_norm: float = 5.0, acoustic_spike_db: float = 132.0,
    ) -> PolicyVersionRecord:
        """Activate an existing or newly registered policy version with optimistic locking."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            prev_ver, cur_rev = self._require_revision(expected_revision)
            new_rev, now = cur_rev + 1, _utc_now()
            self._conn.execute("UPDATE policy_versions SET is_active = 0")
            if self._conn.execute("SELECT 1 FROM policy_versions WHERE policy_version = ?", (policy_version,)).fetchone() is None:
                self._conn.execute(
                    "INSERT INTO policy_versions VALUES (?, ?, 1e-6, ?, ?, ?, ?, ?, 1, 0, ?)",
                    (policy_version, new_rev, ridge_lambda, base_lr, decay_rate, clip_norm, acoustic_spike_db, now),
                )
            else:
                self._conn.execute(
                    "UPDATE policy_versions SET is_active = 1, frozen = 0, revision = ? WHERE policy_version = ?",
                    (new_rev, policy_version),
                )
            self._conn.execute("UPDATE ledger_state SET active_version = ?, revision = ?, updated_at = ? WHERE id = 1", (policy_version, new_rev, now))
            self._audit("POLICY_ACTIVATED", policy_version, new_rev, "POLICY", {"from": prev_ver}, now)
            self._conn.execute("COMMIT")
        except Exception:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise
        return self.get_active_policy()

    def commit_batch(
        self, batch_id: str, payload_digest: str, policy_version: str, expected_revision: int | None,
        valid_count: int, quarantined_count: int, parity_diff: float, step_index: int,
        weights: tuple[float, ...], bias: float, normal_coeffs: tuple[float, ...],
        normal_intercept: float, sample_count: int,
    ) -> CommitReceipt:
        """Commit a verified batch and checkpoint snapshot idempotently in SQLite WAL."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            existing = self._conn.execute("SELECT * FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone()
            if existing is not None:
                if existing["payload_digest"] == payload_digest and existing["status"] == "COMMITTED":
                    self._conn.execute("COMMIT")
                    return CommitReceipt(
                        batch_id=batch_id, policy_version=existing["policy_version"], revision=int(existing["revision"]),
                        deduplicated=True, status="COMMITTED", checkpoint_id=existing["checkpoint_id"],
                        payload_digest=payload_digest, message="idempotent_replay",
                    )
                if existing["payload_digest"] != payload_digest:
                    raise PayloadConflictError(f"batch_id {batch_id} exists with different payload digest")

            active_ver, cur_rev = self._require_revision(None)
            pol = self._conn.execute("SELECT frozen FROM policy_versions WHERE policy_version = ?", (policy_version,)).fetchone()
            now = _utc_now()
            if pol is None or bool(pol["frozen"]) or policy_version != active_ver:
                self._audit("STALE_POLICY_FREEZE", policy_version, cur_rev, batch_id, {"active_version": active_ver}, now)
                self._conn.execute("COMMIT")
                raise StalePolicyError(f"policy {policy_version} is stale or frozen; active policy is {active_ver}")

            if expected_revision is not None and expected_revision != cur_rev:
                raise OptimisticLockError(f"expected revision {expected_revision}, active revision is {cur_rev}")

            new_rev = cur_rev + 1
            ckpt_id = f"ckpt-{batch_id}-r{new_rev}"
            self._conn.execute(
                "INSERT INTO batch_commits VALUES (?, ?, ?, ?, ?, ?, ?, 'COMMITTED', ?, ?)",
                (batch_id, payload_digest, policy_version, new_rev, valid_count, quarantined_count, parity_diff, ckpt_id, now),
            )
            self._conn.execute(
                "INSERT INTO checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?)",
                (ckpt_id, batch_id, policy_version, new_rev, step_index, json.dumps(list(weights)), float(bias), json.dumps(list(normal_coeffs)), float(normal_intercept), sample_count, now),
            )
            self._conn.execute("UPDATE ledger_state SET revision = ?, updated_at = ? WHERE id = 1", (new_rev, now))
            self._audit("BATCH_COMMITTED", policy_version, new_rev, batch_id, {"valid_count": valid_count, "quarantined": quarantined_count}, now)
            self._conn.execute("COMMIT")
            return CommitReceipt(batch_id, policy_version, new_rev, False, "COMMITTED", ckpt_id, payload_digest, "committed")
        except StalePolicyError:
            raise
        except Exception:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise

    def rollback_policy(self, target_version: str, expected_revision: int | None = None) -> RollbackReceipt:
        """Roll back to target_version, freezing superseded batches and checkpoints."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            cur_ver, cur_rev = self._require_revision(expected_revision)
            if self._conn.execute("SELECT 1 FROM policy_versions WHERE policy_version = ?", (target_version,)).fetchone() is None:
                raise LedgerError(f"unknown policy version: {target_version}")
            new_rev, now = cur_rev + 1, _utc_now()
            frozen_b = self._conn.execute("UPDATE batch_commits SET status = 'FROZEN' WHERE policy_version != ? AND status = 'COMMITTED'", (target_version,)).rowcount
            frozen_c = self._conn.execute("UPDATE checkpoints SET status = 'FROZEN' WHERE policy_version != ? AND status = 'ACTIVE'", (target_version,)).rowcount
            self._conn.execute("UPDATE policy_versions SET is_active = 0, frozen = 1 WHERE policy_version != ?", (target_version,))
            self._conn.execute("UPDATE policy_versions SET is_active = 1, frozen = 0, revision = ? WHERE policy_version = ?", (new_rev, target_version))
            self._conn.execute("UPDATE ledger_state SET active_version = ?, revision = ?, updated_at = ? WHERE id = 1", (target_version, new_rev, now))
            restored = self._conn.execute("SELECT checkpoint_id FROM checkpoints WHERE policy_version = ? AND status = 'ACTIVE' ORDER BY revision DESC LIMIT 1", (target_version,)).fetchone()
            restored_id = restored["checkpoint_id"] if restored is not None else f"ckpt-clean-{target_version}"
            self._audit("POLICY_ROLLBACK", target_version, new_rev, "ROLLBACK", {"from": cur_ver, "frozen_batches": frozen_b, "frozen_checkpoints": frozen_c}, now)
            self._conn.execute("COMMIT")
            return RollbackReceipt(cur_ver, target_version, new_rev, frozen_b, frozen_c, restored_id)
        except Exception:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise

    def retract_late_batch(self, batch_id: str, expected_revision: int | None = None) -> dict[str, Any]:
        """Retract a late/corrupted batch and freeze dependent checkpoints."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            _, cur_rev = self._require_revision(expected_revision)
            row = self._conn.execute("SELECT policy_version, revision FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone()
            if row is None:
                raise LedgerError(f"unknown batch_id: {batch_id}")
            target_rev, new_rev, now = int(row["revision"]), cur_rev + 1, _utc_now()
            self._conn.execute("UPDATE batch_commits SET status = 'RETRACTED' WHERE batch_id = ?", (batch_id,))
            frozen_ckpts = self._conn.execute("UPDATE checkpoints SET status = 'FROZEN' WHERE revision >= ? AND status = 'ACTIVE'", (target_rev,)).rowcount
            frozen_batches = self._conn.execute("UPDATE batch_commits SET status = 'FROZEN' WHERE revision > ? AND status = 'COMMITTED'", (target_rev,)).rowcount
            self._conn.execute("UPDATE ledger_state SET revision = ?, updated_at = ? WHERE id = 1", (new_rev, now))
            self._audit("BATCH_RETRACTED", row["policy_version"], new_rev, batch_id, {"frozen_checkpoints": frozen_ckpts, "frozen_batches": frozen_batches}, now)
            self._conn.execute("COMMIT")
            return {
                "batch_id": batch_id, "new_revision": new_rev,
                "frozen_checkpoints": frozen_ckpts, "frozen_batches": frozen_batches,
                "restored_checkpoint_id": self.get_latest_checkpoint().checkpoint_id,
            }
        except Exception:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise

    def get_state_summary(self) -> dict[str, Any]:
        """Return current ledger state, active checkpoint, and batch status counts."""
        policy = self.get_active_policy()
        ckpt = self.get_latest_checkpoint(policy.policy_version)
        counts = {row["status"]: int(row["cnt"]) for row in self._conn.execute("SELECT status, COUNT(*) AS cnt FROM batch_commits GROUP BY status").fetchall()}
        return {
            "active_policy": {
                "policy_version": policy.policy_version, "revision": policy.revision,
                "ridge_lambda": policy.ridge_lambda, "base_lr": policy.base_lr,
                "decay_rate": policy.decay_rate, "clip_norm": policy.clip_norm,
                "acoustic_spike_db": policy.acoustic_spike_db, "frozen": policy.frozen,
            },
            "latest_checkpoint": {
                "checkpoint_id": ckpt.checkpoint_id, "batch_id": ckpt.batch_id,
                "revision": ckpt.revision, "step_index": ckpt.step_index,
                "weights": list(ckpt.weights), "bias": ckpt.bias,
                "normal_coeffs": list(ckpt.normal_coeffs), "normal_intercept": ckpt.normal_intercept,
                "sample_count": ckpt.sample_count, "status": ckpt.status,
            },
            "batch_status_counts": counts,
        }

    def list_audit_records(self, limit: int = 50) -> dict[str, Any]:
        """Return recent batch commits and audit events."""
        batches = [dict(row) for row in self._conn.execute("SELECT * FROM batch_commits ORDER BY revision DESC LIMIT ?", (limit,)).fetchall()]
        events = []
        for row in self._conn.execute("SELECT * FROM audit_events ORDER BY event_id DESC LIMIT ?", (limit,)).fetchall():
            item = dict(row)
            item["detail"] = json.loads(item.pop("detail_json"))
            events.append(item)
        return {"batches": batches, "events": events}
