"""SQLite WAL ledger for tunnel operating-condition policies and checkpoints."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Sequence

from .contracts import (
    BatchWithdrawnError,
    CheckpointSnapshot,
    CommitReceipt,
    LedgerError,
    OptimisticLockError,
    PayloadConflictError,
    PolicyVersionRecord,
    ReconciliationError,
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
        # Serializes read-modify-write transactions across ThreadingHTTPServer
        # worker threads so concurrent replay cannot interleave WAL mutations.
        self._lock = threading.RLock()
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
            CREATE TABLE IF NOT EXISTS withdrawn_batches (
                batch_id TEXT PRIMARY KEY, reason TEXT NOT NULL, category TEXT NOT NULL,
                policy_version TEXT NOT NULL, revision INTEGER NOT NULL,
                detail_json TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS batch_payloads (
                batch_id TEXT PRIMARY KEY, payload_json TEXT NOT NULL,
                options_json TEXT NOT NULL DEFAULT '{}', sample_count INTEGER NOT NULL DEFAULT 0,
                byte_size INTEGER NOT NULL DEFAULT 0, stored_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS alerts (
                alert_id INTEGER PRIMARY KEY AUTOINCREMENT, code TEXT NOT NULL,
                severity TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'OPEN',
                batch_id TEXT NOT NULL DEFAULT '', policy_version TEXT NOT NULL DEFAULT '',
                revision INTEGER NOT NULL DEFAULT 0, message TEXT NOT NULL,
                detail_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL,
                resolved_at TEXT
            );
            CREATE TABLE IF NOT EXISTS publication_state (
                id INTEGER PRIMARY KEY CHECK (id = 1), state TEXT NOT NULL,
                active_checkpoint_id TEXT, reconciliation_id TEXT, reason TEXT NOT NULL DEFAULT '',
                detail_json TEXT NOT NULL DEFAULT '{}', updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS reconciliation_runs (
                reconciliation_id TEXT PRIMARY KEY, strategy TEXT NOT NULL, status TEXT NOT NULL,
                policy_version TEXT NOT NULL, report_json TEXT NOT NULL,
                created_at TEXT NOT NULL, finished_at TEXT
            );
            CREATE TABLE IF NOT EXISTS recovery_stage_events (
                stage_id INTEGER PRIMARY KEY AUTOINCREMENT, reconciliation_id TEXT NOT NULL,
                stage_index INTEGER NOT NULL, batch_id TEXT NOT NULL, alert_code TEXT NOT NULL,
                detail_json TEXT NOT NULL, revision INTEGER NOT NULL, created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts(status, alert_id DESC);
            CREATE INDEX IF NOT EXISTS idx_stage_recon ON recovery_stage_events(reconciliation_id, stage_index);
            """
        )

    def _add_alert(
        self, code: str, severity: str, message: str, now: str,
        batch_id: str = "", policy_version: str = "", revision: int = 0,
        detail: dict[str, Any] | None = None, status: str = "OPEN",
    ) -> int:
        """Insert one alert row (must run inside the caller's transaction)."""
        cur = self._conn.execute(
            "INSERT INTO alerts (code, severity, status, batch_id, policy_version, revision, "
            "message, detail_json, created_at, resolved_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                code, severity, status, batch_id, policy_version, revision, message,
                json.dumps(detail or {}, ensure_ascii=True), now, now if status == "RESOLVED" else None,
            ),
        )
        return int(cur.lastrowid)

    def _resolve_open_alerts(self, codes: Sequence[str] | None, now: str) -> int:
        """Resolve open alerts, optionally restricted to a set of codes."""
        if codes is None:
            cur = self._conn.execute(
                "UPDATE alerts SET status = 'RESOLVED', resolved_at = ? WHERE status = 'OPEN'", (now,)
            )
        else:
            placeholders = ",".join("?" for _ in codes)
            cur = self._conn.execute(
                f"UPDATE alerts SET status = 'RESOLVED', resolved_at = ? "
                f"WHERE status = 'OPEN' AND code IN ({placeholders})",
                (now, *codes),
            )
        return int(cur.rowcount)

    def _upsert_publication(
        self, state: str, now: str, active_checkpoint_id: str | None = None,
        reconciliation_id: str | None = None, reason: str = "", detail: dict[str, Any] | None = None,
    ) -> None:
        """Insert or update the singleton publication-state row (in transaction)."""
        self._conn.execute(
            "INSERT INTO publication_state (id, state, active_checkpoint_id, reconciliation_id, "
            "reason, detail_json, updated_at) VALUES (1, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET state = excluded.state, "
            "active_checkpoint_id = excluded.active_checkpoint_id, "
            "reconciliation_id = excluded.reconciliation_id, reason = excluded.reason, "
            "detail_json = excluded.detail_json, updated_at = excluded.updated_at",
            (state, active_checkpoint_id, reconciliation_id, reason,
             json.dumps(detail or {}, ensure_ascii=True), now),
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
            self._conn.execute(
                "INSERT INTO publication_state (id, state, active_checkpoint_id, reconciliation_id, reason, detail_json, updated_at) "
                "VALUES (1, 'PUBLISHED', 'ckpt-init-v1', NULL, 'initial_seed', '{}', ?)",
                (now,),
            )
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
        with self._lock:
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
        raw_samples: Any = None, options: dict[str, Any] | None = None,
    ) -> CommitReceipt:
        """Commit a verified batch and checkpoint snapshot idempotently in SQLite WAL.

        Withdrawn/retracted batch ids are tombstones: every replay (same digest
        or not) is blocked and raises :class:`BatchWithdrawnError`; the blocked
        attempt is recorded as an alert and audit event in the same transaction
        so concurrent replay warnings advance together with the ledger.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            now = _utc_now()
            try:
                existing = self._conn.execute("SELECT * FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone()
                tombstone = self._conn.execute(
                    "SELECT reason, category FROM withdrawn_batches WHERE batch_id = ?", (batch_id,)
                ).fetchone()
                if (existing is not None and existing["status"] in ("WITHDRAWN", "RETRACTED")) or tombstone is not None:
                    _, cur_rev = self._require_revision(None)
                    reason = (
                        tombstone["reason"] if tombstone is not None
                        else f"batch {batch_id} is marked {existing['status']}"
                    )
                    self._add_alert(
                        "WITHDRAWN_REPLAY_BLOCKED", "WARNING",
                        f"retry/replay of withdrawn batch {batch_id} was blocked: {reason}",
                        now, batch_id=batch_id, policy_version=policy_version, revision=cur_rev,
                        detail={"reason": reason, "existing_status": existing["status"] if existing else None},
                    )
                    self._audit(
                        "WITHDRAWN_REPLAY_BLOCKED", policy_version, cur_rev, batch_id,
                        {"reason": reason, "blocked": True}, now,
                    )
                    self._conn.execute("COMMIT")
                    raise BatchWithdrawnError(
                        f"batch {batch_id} is withdrawn/retracted and cannot be recommitted: {reason}"
                    )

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
                if raw_samples is not None:
                    payload_text = json.dumps(
                        raw_samples, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str,
                    )
                    options_text = json.dumps(
                        options or {}, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str,
                    )
                    sample_len = len(raw_samples) if hasattr(raw_samples, "__len__") else 0
                    self._conn.execute(
                        "INSERT INTO batch_payloads (batch_id, payload_json, options_json, sample_count, byte_size, stored_at) "
                        "VALUES (?, ?, ?, ?, ?, ?) "
                        "ON CONFLICT(batch_id) DO UPDATE SET payload_json = excluded.payload_json, "
                        "options_json = excluded.options_json, sample_count = excluded.sample_count, "
                        "byte_size = excluded.byte_size, stored_at = excluded.stored_at",
                        (batch_id, payload_text, options_text, sample_len, len(payload_text.encode("utf-8")), now),
                    )
                self._conn.execute("UPDATE ledger_state SET revision = ?, updated_at = ? WHERE id = 1", (new_rev, now))
                self._audit("BATCH_COMMITTED", policy_version, new_rev, batch_id, {"valid_count": valid_count, "quarantined": quarantined_count}, now)
                self._conn.execute("COMMIT")
                return CommitReceipt(batch_id, policy_version, new_rev, False, "COMMITTED", ckpt_id, payload_digest, "committed")
            except BatchWithdrawnError:
                raise
            except StalePolicyError:
                raise
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def rollback_policy(self, target_version: str, expected_revision: int | None = None) -> RollbackReceipt:
        """Roll back to target_version, freezing superseded batches and checkpoints.

        Withdrawal tombstones and WITHDRAWN/RETRACTED batch statuses are never
        touched by a policy rollback, so a rollback cannot resurrect a withdrawn
        batch or its excluded data.
        """
        with self._lock:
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
                withdrawn_count = int(self._conn.execute("SELECT COUNT(*) AS cnt FROM withdrawn_batches").fetchone()["cnt"])
                self._audit("POLICY_ROLLBACK", target_version, new_rev, "ROLLBACK", {"from": cur_ver, "frozen_batches": frozen_b, "frozen_checkpoints": frozen_c, "withdrawn_tombstones": withdrawn_count}, now)
                if withdrawn_count > 0:
                    # A rollback while withdrawal tombstones exist must not publish
                    # the restored older fit as healthy; recovery reconciliation owns
                    # the next publication transition.
                    self._upsert_publication(
                        "DEGRADED", now, active_checkpoint_id=restored_id,
                        reason=f"policy_rollback_while_{withdrawn_count}_batch(es)_withdrawn",
                        detail={"from_version": cur_ver, "withdrawn_count": withdrawn_count},
                    )
                    self._add_alert(
                        "ROLLBACK_WITH_WITHDRAWAL_PRESENT", "WARNING",
                        f"policy rolled back {cur_ver} -> {target_version}; {withdrawn_count} "
                        "withdrawn batch tombstone(s) preserved and remain excluded",
                        now, policy_version=target_version, revision=new_rev,
                        detail={"from_version": cur_ver, "to_version": target_version, "withdrawn_count": withdrawn_count},
                    )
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

    def retract_late_batch(self, batch_id: str, expected_revision: int | None = None) -> dict[str, Any]:
        """Retract a late/corrupted batch and freeze dependent checkpoints."""
        with self._lock:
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
                self._add_alert(
                    "BATCH_RETRACTED", "CRITICAL", f"late batch {batch_id} retracted; {frozen_batches} dependent batch(es) frozen",
                    now, batch_id=batch_id, policy_version=row["policy_version"], revision=new_rev,
                    detail={"frozen_checkpoints": frozen_ckpts, "frozen_batches": frozen_batches},
                )
                self._upsert_publication(
                    "DEGRADED", now, reason=f"late_batch_retracted:{batch_id}",
                    detail={"batch_id": batch_id, "frozen_batches": frozen_batches},
                )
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

    def withdraw_batch(
        self,
        batch_id: str,
        reason: str = "water_tunnel_blocked_hole_withdrawal",
        category: str = "blocked_hole_batch",
        expected_revision: int | None = None,
        detail: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Withdraw a tunnel batch (the blocked-hole run) and plant a durable tombstone.

        The withdrawn batch is marked ``WITHDRAWN``, its own and all later
        dependent checkpoints/batches are frozen (the incident's cascade that
        disabled healthy follow-on batches), a critical alert is raised and the
        publication pointer enters ``DEGRADED``. Repeated withdrawals are
        idempotent; retries and policy rollbacks cannot remove the tombstone.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                _, cur_rev = self._require_revision(expected_revision)
                row = self._conn.execute("SELECT policy_version, revision, status FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone()
                if row is None:
                    raise LedgerError(f"unknown batch_id: {batch_id}")
                existing_tomb = self._conn.execute(
                    "SELECT revision, created_at FROM withdrawn_batches WHERE batch_id = ?", (batch_id,)
                ).fetchone()
                now = _utc_now()
                if existing_tomb is not None:
                    self._conn.execute("COMMIT")
                    return {
                        "batch_id": batch_id, "deduplicated": True,
                        "new_revision": int(existing_tomb["revision"]),
                        "status": "WITHDRAWN", "category": category, "reason": reason,
                        "frozen_checkpoints": 0, "frozen_batches": 0,
                        "restored_checkpoint_id": self.get_latest_checkpoint(row["policy_version"]).checkpoint_id,
                    }

                target_rev, new_rev = int(row["revision"]), cur_rev + 1
                self._conn.execute(
                    "INSERT INTO withdrawn_batches (batch_id, reason, category, policy_version, revision, detail_json, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (batch_id, reason, category, row["policy_version"], new_rev, json.dumps(detail or {}, ensure_ascii=True), now),
                )
                self._conn.execute("UPDATE batch_commits SET status = 'WITHDRAWN' WHERE batch_id = ?", (batch_id,))
                frozen_ckpts = self._conn.execute(
                    "UPDATE checkpoints SET status = 'FROZEN' WHERE revision >= ? AND status = 'ACTIVE'", (target_rev,)
                ).rowcount
                frozen_batches = self._conn.execute(
                    "UPDATE batch_commits SET status = 'FROZEN' WHERE revision > ? AND status = 'COMMITTED'", (target_rev,)
                ).rowcount
                self._conn.execute("UPDATE ledger_state SET revision = ?, updated_at = ? WHERE id = 1", (new_rev, now))
                restored = self._conn.execute(
                    "SELECT checkpoint_id FROM checkpoints WHERE policy_version = ? AND status = 'ACTIVE' ORDER BY revision DESC LIMIT 1",
                    (row["policy_version"],),
                ).fetchone()
                restored_id = restored["checkpoint_id"] if restored is not None else f"ckpt-clean-{row['policy_version']}"
                self._upsert_publication(
                    "DEGRADED", now, active_checkpoint_id=restored_id,
                    reason=f"batch_withdrawn:{batch_id}",
                    detail={
                        "withdrawn_batch_id": batch_id, "category": category, "reason": reason,
                        "frozen_batches": frozen_batches, "frozen_checkpoints": frozen_ckpts,
                        "restored_checkpoint_id": restored_id,
                    },
                )
                alert_id = self._add_alert(
                    "BATCH_WITHDRAWN", "CRITICAL",
                    f"batch {batch_id} withdrawn ({category}: {reason}); {frozen_batches} subsequent "
                    f"batch(es) and {frozen_ckpts} checkpoint(s) frozen; publication degraded to earlier fit",
                    now, batch_id=batch_id, policy_version=row["policy_version"], revision=new_rev,
                    detail={"category": category, "reason": reason, "frozen_batches": frozen_batches,
                            "frozen_checkpoints": frozen_ckpts, "restored_checkpoint_id": restored_id},
                )
                self._audit(
                    "BATCH_WITHDRAWN", row["policy_version"], new_rev, batch_id,
                    {"reason": reason, "category": category, "frozen_checkpoints": frozen_ckpts,
                     "frozen_batches": frozen_batches, "alert_id": alert_id}, now,
                )
                self._conn.execute("COMMIT")
                return {
                    "batch_id": batch_id, "deduplicated": False, "new_revision": new_rev,
                    "status": "WITHDRAWN", "category": category, "reason": reason,
                    "frozen_checkpoints": frozen_ckpts, "frozen_batches": frozen_batches,
                    "restored_checkpoint_id": restored_id, "alert_id": alert_id,
                }
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def is_withdrawn(self, batch_id: str) -> bool:
        """Return True when a durable withdrawal tombstone exists for batch_id."""
        return self._conn.execute(
            "SELECT 1 FROM withdrawn_batches WHERE batch_id = ?", (batch_id,)
        ).fetchone() is not None

    def list_withdrawn(self) -> list[dict[str, Any]]:
        """Return all withdrawal tombstones ordered by ledger revision."""
        rows = self._conn.execute("SELECT * FROM withdrawn_batches ORDER BY revision ASC").fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["detail"] = json.loads(item.pop("detail_json"))
            result.append(item)
        return result

    def list_batch_payloads(self) -> list[dict[str, Any]]:
        """Return persisted raw payloads joined with current batch commit status."""
        rows = self._conn.execute(
            "SELECT p.batch_id AS batch_id, p.payload_json AS payload_json, p.options_json AS options_json, "
            "p.sample_count AS payload_sample_count, c.status AS status, c.policy_version AS policy_version, "
            "c.revision AS revision, c.valid_count AS valid_count, c.quarantined_count AS quarantined_count "
            "FROM batch_payloads p JOIN batch_commits c ON c.batch_id = p.batch_id "
            "ORDER BY c.revision ASC"
        ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["samples"] = json.loads(item.pop("payload_json"))
            item["options"] = json.loads(item.pop("options_json") or "{}")
            out.append(item)
        return out

    def get_publication_state(self) -> dict[str, Any]:
        """Return the singleton publication/release state and its pointer."""
        row = self._conn.execute("SELECT * FROM publication_state WHERE id = 1").fetchone()
        if row is None:
            return {"state": "PUBLISHED", "active_checkpoint_id": None, "reconciliation_id": None,
                    "reason": "default", "detail": {}, "updated_at": None}
        return {
            "state": row["state"], "active_checkpoint_id": row["active_checkpoint_id"],
            "reconciliation_id": row["reconciliation_id"], "reason": row["reason"],
            "detail": json.loads(row["detail_json"] or "{}"), "updated_at": row["updated_at"],
        }

    def list_alerts(self, limit: int = 100, status: str | None = None) -> dict[str, Any]:
        """Return alert rows (newest first) plus open/severity summary counts."""
        if status is not None:
            rows = self._conn.execute(
                "SELECT * FROM alerts WHERE status = ? ORDER BY alert_id DESC LIMIT ?", (status, limit)
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM alerts ORDER BY alert_id DESC LIMIT ?", (limit,)
            ).fetchall()
        alerts = []
        for row in rows:
            item = dict(row)
            item["detail"] = json.loads(item.pop("detail_json") or "{}")
            alerts.append(item)
        summary: dict[str, int] = {}
        for row in self._conn.execute(
            "SELECT status, severity, COUNT(*) AS cnt FROM alerts GROUP BY status, severity"
        ).fetchall():
            summary[f"{row['status']}:{row['severity']}"] = int(row["cnt"])
        open_codes = {
            row["code"]: int(row["cnt"])
            for row in self._conn.execute(
                "SELECT code, COUNT(*) AS cnt FROM alerts WHERE status = 'OPEN' GROUP BY code"
            ).fetchall()
        }
        return {"alerts": alerts, "counts": summary, "open_codes": open_codes,
                "open_total": sum(open_codes.values())}

    def begin_reconciliation(self, reconciliation_id: str, strategy: str, policy_version: str) -> dict[str, Any]:
        """Record reconciliation start and move publication to RECONCILING (one tx)."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                _, cur_rev = self._require_revision(None)
                now = _utc_now()
                self._conn.execute(
                    "INSERT INTO reconciliation_runs (reconciliation_id, strategy, status, policy_version, "
                    "report_json, created_at, finished_at) VALUES (?, ?, 'RUNNING', ?, '{}', ?, NULL) "
                    "ON CONFLICT(reconciliation_id) DO UPDATE SET strategy = excluded.strategy, status = 'RUNNING', "
                    "report_json = '{}', created_at = excluded.created_at, finished_at = NULL",
                    (reconciliation_id, strategy, policy_version, now),
                )
                self._upsert_publication(
                    "RECONCILING", now, reconciliation_id=reconciliation_id,
                    reason=f"reconciliation_{strategy}_started", detail={"strategy": strategy},
                )
                alert_id = self._add_alert(
                    "RECONCILIATION_STARTED", "INFO",
                    f"recovery reconciliation {reconciliation_id} started via {strategy}",
                    now, policy_version=policy_version, revision=cur_rev,
                    detail={"reconciliation_id": reconciliation_id, "strategy": strategy},
                )
                self._audit("RECONCILIATION_STARTED", policy_version, cur_rev, reconciliation_id,
                            {"strategy": strategy, "alert_id": alert_id}, now)
                self._conn.execute("COMMIT")
                return {"reconciliation_id": reconciliation_id, "revision": cur_rev, "alert_id": alert_id}
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def record_recovery_stage(
        self, reconciliation_id: str, stage_index: int, batch_id: str, alert_code: str,
        severity: str, message: str, policy_version: str, detail: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append one staged-release progress event and its alert in the ledger."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                _, cur_rev = self._require_revision(None)
                new_rev = cur_rev + 1
                now = _utc_now()
                self._conn.execute(
                    "INSERT INTO recovery_stage_events (reconciliation_id, stage_index, batch_id, alert_code, "
                    "detail_json, revision, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (reconciliation_id, stage_index, batch_id, alert_code,
                     json.dumps(detail or {}, ensure_ascii=True), new_rev, now),
                )
                alert_id = self._add_alert(
                    alert_code, severity, message, now, batch_id=batch_id,
                    policy_version=policy_version, revision=new_rev,
                    detail={"reconciliation_id": reconciliation_id, "stage_index": stage_index, **(detail or {})},
                )
                self._conn.execute("UPDATE ledger_state SET revision = ?, updated_at = ? WHERE id = 1", (new_rev, now))
                self._audit("RECOVERY_STAGE_RELEASED", policy_version, new_rev, batch_id,
                            {"reconciliation_id": reconciliation_id, "stage_index": stage_index,
                             "alert_code": alert_code, "alert_id": alert_id}, now)
                self._conn.execute("COMMIT")
                return {"stage_index": stage_index, "revision": new_rev, "alert_id": alert_id}
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def complete_reconciliation(
        self,
        reconciliation_id: str,
        report: dict[str, Any],
        policy_version: str,
        strategy: str,
        coefficients: tuple[float, ...],
        intercept: float,
        sample_count: int,
        step_index: int,
        covered_batch_ids: Sequence[str],
        publish: bool,
    ) -> dict[str, Any]:
        """Persist the reconciliation report and (when verified) promote the fit.

        On successful parity + coverage the reconciled normal-equation fit is
        inserted as an ACTIVE checkpoint, covered healthy batches are marked
        ``RECONCILED``, open recovery alerts are resolved, and publication
        returns to ``PUBLISHED`` pointing at the reconciled checkpoint — all in
        one transaction so readers observe account and alerts atomically.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                _, cur_rev = self._require_revision(None)
                now = _utc_now()
                report_status = "COMPLETED" if publish else "PARITY_MISMATCH"
                self._conn.execute(
                    "UPDATE reconciliation_runs SET status = ?, report_json = ?, finished_at = ? "
                    "WHERE reconciliation_id = ?",
                    (report_status, json.dumps(report, ensure_ascii=True, default=str), now, reconciliation_id),
                )
                if not publish:
                    self._upsert_publication(
                        "DEGRADED", now, reconciliation_id=reconciliation_id,
                        reason="reconciliation_parity_or_coverage_failed",
                        detail={"parity_passed": report.get("parity_passed"),
                                "coverage_complete": report.get("coverage_complete"),
                                "shard_parity_diff": report.get("shard_parity_diff")},
                    )
                    alert_id = self._add_alert(
                        "RECONCILIATION_PARITY_FAILED", "CRITICAL",
                        f"reconciliation {reconciliation_id} did not verify "
                        f"(parity={report.get('parity_passed')}, coverage={report.get('coverage_complete')}); "
                        "publication stays degraded",
                        now, policy_version=policy_version, revision=cur_rev,
                        detail={"reconciliation_id": reconciliation_id,
                                "shard_parity_diff": report.get("shard_parity_diff")},
                    )
                    self._audit("RECONCILIATION_FAILED", policy_version, cur_rev, reconciliation_id,
                                {"alert_id": alert_id}, now)
                    self._conn.execute("COMMIT")
                    return {"reconciliation_id": reconciliation_id, "published": False,
                            "revision": cur_rev, "alert_id": alert_id}

                new_rev = cur_rev + 1
                ckpt_id = f"ckpt-recon-{reconciliation_id}"
                self._conn.execute(
                    "INSERT INTO checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?) "
                    "ON CONFLICT(checkpoint_id) DO UPDATE SET weights_json = excluded.weights_json, "
                    "bias = excluded.bias, normal_coeffs_json = excluded.normal_coeffs_json, "
                    "normal_intercept = excluded.normal_intercept, sample_count = excluded.sample_count, "
                    "status = 'ACTIVE', created_at = excluded.created_at",
                    (ckpt_id, f"RECON-{reconciliation_id}", policy_version, new_rev, step_index,
                     json.dumps(list(coefficients)), float(intercept), json.dumps(list(coefficients)),
                     float(intercept), sample_count, now),
                )
                reconciled_batches = 0
                if covered_batch_ids:
                    placeholders = ",".join("?" for _ in covered_batch_ids)
                    reconciled_batches = self._conn.execute(
                        f"UPDATE batch_commits SET status = 'RECONCILED' "
                        f"WHERE batch_id IN ({placeholders}) AND status IN ('COMMITTED', 'FROZEN')",
                        tuple(covered_batch_ids),
                    ).rowcount
                resolved = self._resolve_open_alerts(
                    ("BATCH_WITHDRAWN", "BATCH_RETRACTED", "WITHDRAWN_REPLAY_BLOCKED",
                     "RECONCILIATION_STARTED", "ROLLBACK_WITH_WITHDRAWAL_PRESENT",
                     "STAGE_PARTIAL_FIT", "STAGE_RELEASE_WARNING"), now,
                )
                self._upsert_publication(
                    "PUBLISHED", now, active_checkpoint_id=ckpt_id,
                    reconciliation_id=reconciliation_id, reason="reconciled_full_round_fit_promoted",
                    detail={"reconciled_batches": reconciled_batches, "sample_count": sample_count,
                            "shard_parity_diff": report.get("shard_parity_diff"),
                            "excluded": report.get("exclusion_counts", {})},
                )
                alert_id = self._add_alert(
                    "RECOVERY_PUBLISHED", "INFO",
                    f"recovery {reconciliation_id} verified shard/full parity "
                    f"(diff={report.get('shard_parity_diff')}); reconciled fit {ckpt_id} published",
                    now, policy_version=policy_version, revision=new_rev,
                    detail={"reconciliation_id": reconciliation_id, "checkpoint_id": ckpt_id,
                            "resolved_alerts": resolved, "reconciled_batches": reconciled_batches},
                    status="RESOLVED",
                )
                self._conn.execute("UPDATE ledger_state SET revision = ?, updated_at = ? WHERE id = 1", (new_rev, now))
                self._audit(
                    "RECONCILIATION_APPLIED", policy_version, new_rev, reconciliation_id,
                    {"checkpoint_id": ckpt_id, "sample_count": sample_count,
                     "reconciled_batches": reconciled_batches, "resolved_alerts": resolved,
                     "shard_parity_diff": report.get("shard_parity_diff"), "alert_id": alert_id}, now,
                )
                self._conn.execute("COMMIT")
                return {"reconciliation_id": reconciliation_id, "published": True,
                        "checkpoint_id": ckpt_id, "revision": new_rev, "alert_id": alert_id,
                        "resolved_alerts": resolved, "reconciled_batches": reconciled_batches}
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def list_reconciliation_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent reconciliation runs with their full reports."""
        rows = self._conn.execute(
            "SELECT * FROM reconciliation_runs ORDER BY rowid DESC LIMIT ?", (limit,)
        ).fetchall()
        runs = []
        for row in rows:
            item = dict(row)
            item["report"] = json.loads(item.pop("report_json") or "{}")
            runs.append(item)
        return runs

    def list_recovery_stages(self, reconciliation_id: str) -> list[dict[str, Any]]:
        """Return staged-release events for one reconciliation in stage order."""
        rows = self._conn.execute(
            "SELECT * FROM recovery_stage_events WHERE reconciliation_id = ? ORDER BY stage_index ASC",
            (reconciliation_id,),
        ).fetchall()
        out = []
        for row in rows:
            item = dict(row)
            item["detail"] = json.loads(item.pop("detail_json") or "{}")
            out.append(item)
        return out

    def get_state_summary(self) -> dict[str, Any]:
        """Return current ledger state, active checkpoint, and batch status counts."""
        policy = self.get_active_policy()
        ckpt = self.get_latest_checkpoint(policy.policy_version)
        counts = {row["status"]: int(row["cnt"]) for row in self._conn.execute("SELECT status, COUNT(*) AS cnt FROM batch_commits GROUP BY status").fetchall()}
        withdrawn_count = int(self._conn.execute("SELECT COUNT(*) AS cnt FROM withdrawn_batches").fetchone()["cnt"])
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
            "withdrawn_batch_count": withdrawn_count,
            "publication": self.get_publication_state(),
            "alerts": self.get_alert_summary(),
        }

    def get_alert_summary(self) -> dict[str, Any]:
        """Compact alert-board counters kept consistent with ledger transactions."""
        open_total = int(self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM alerts WHERE status = 'OPEN'"
        ).fetchone()["cnt"])
        critical_open = int(self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM alerts WHERE status = 'OPEN' AND severity = 'CRITICAL'"
        ).fetchone()["cnt"])
        open_codes = {
            row["code"]: int(row["cnt"])
            for row in self._conn.execute(
                "SELECT code, COUNT(*) AS cnt FROM alerts WHERE status = 'OPEN' GROUP BY code"
            ).fetchall()
        }
        return {"open_total": open_total, "critical_open": critical_open, "open_codes": open_codes}

    def list_audit_records(self, limit: int = 50) -> dict[str, Any]:
        """Return recent batch commits and audit events."""
        batches = [dict(row) for row in self._conn.execute("SELECT * FROM batch_commits ORDER BY revision DESC LIMIT ?", (limit,)).fetchall()]
        events = []
        for row in self._conn.execute("SELECT * FROM audit_events ORDER BY event_id DESC LIMIT ?", (limit,)).fetchall():
            item = dict(row)
            item["detail"] = json.loads(item.pop("detail_json"))
            events.append(item)
        return {"batches": batches, "events": events}
