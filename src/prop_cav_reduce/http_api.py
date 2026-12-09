"""Standard-library HTTP API router and ThreadingHTTPServer for prop_cav_reduce."""

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from prop_cav_reduce.coordinator import HydroCoordinator
from prop_cav_reduce.hydro_ckpt_wal.contracts import (
    BatchWithdrawnError,
    LedgerError,
    OptimisticLockError,
    PayloadConflictError,
    StalePolicyError,
)


class HydroApiRouter:
    """Pure in-process HTTP request dispatcher for testing and live serving."""

    ROUTES = (
        "GET /healthz",
        "GET /routes",
        "GET /api/v1/hydro/state",
        "POST /api/v1/hydro/batches",
        "POST /api/v1/hydro/policies/rollback",
        "GET /api/v1/hydro/audit",
        "POST /api/v1/hydro/recovery/withdraw",
        "POST /api/v1/hydro/recovery/reconcile",
        "GET /api/v1/hydro/recovery/state",
        "GET /api/v1/hydro/alerts",
    )

    def __init__(self, coordinator: HydroCoordinator) -> None:
        self.coordinator = coordinator

    def dispatch(self, method: str, raw_path: str, body: bytes = b"") -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP request and return (status_code, json_payload)."""
        parsed = urlparse(raw_path)
        path = parsed.path
        upper_method = method.upper()

        if upper_method == "GET" and path == "/healthz":
            state = self.coordinator.ledger.get_state_summary()
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "prop_cav_reduce",
                "active_version": state["active_policy"]["policy_version"],
                "revision": state["active_policy"]["revision"],
            }

        if upper_method == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": list(self.ROUTES)}

        if upper_method == "GET" and path == "/api/v1/hydro/state":
            return HTTPStatus.OK, self.coordinator.ledger.get_state_summary()

        if upper_method == "GET" and path == "/api/v1/hydro/audit":
            return HTTPStatus.OK, self.coordinator.ledger.list_audit_records()

        if upper_method == "GET" and path in ("/api/v1/hydro/alerts", "/api/v1/hydro/recovery/alerts"):
            query = parse_qs(parsed.query)
            status = query.get("status", [None])[0]
            limit = int(query.get("limit", ["100"])[0])
            return HTTPStatus.OK, self.coordinator.get_alerts(limit=limit, status=status)

        if upper_method == "GET" and path in ("/api/v1/hydro/recovery/state", "/api/v1/hydro/recovery"):
            return HTTPStatus.OK, self.coordinator.get_recovery_state()

        if upper_method == "POST" and (
            path in ("/api/v1/hydro/recovery/withdraw", "/api/v1/hydro/batches/withdraw")
            or (path.startswith("/api/v1/hydro/batches/") and path.endswith("/withdraw"))
        ):
            try:
                payload = self._parse_json_body(body) if body else {}
                if path.startswith("/api/v1/hydro/batches/") and path.endswith("/withdraw"):
                    path_batch = path[len("/api/v1/hydro/batches/"):-len("/withdraw")]
                    payload.setdefault("batch_id", path_batch)
                batch_id = str(payload.get("batch_id", "")).strip()
                if not batch_id:
                    return HTTPStatus.BAD_REQUEST, {"error": "bad_request", "detail": "batch_id is required"}
                exp_rev = payload.get("expected_revision")
                exp_rev_int = int(exp_rev) if exp_rev is not None else None
                result = self.coordinator.withdraw_batch(
                    batch_id=batch_id,
                    reason=str(payload.get("reason", "water_tunnel_blocked_hole_withdrawal")),
                    category=str(payload.get("category", "blocked_hole_batch")),
                    expected_revision=exp_rev_int,
                    detail=payload.get("detail") if isinstance(payload.get("detail"), dict) else None,
                )
                return HTTPStatus.OK, result
            except OptimisticLockError as exc:
                return HTTPStatus.CONFLICT, {"error": "conflict", "detail": str(exc)}
            except BatchWithdrawnError as exc:
                return HTTPStatus.CONFLICT, {"error": "batch_withdrawn", "withdrawn": True, "detail": str(exc)}
            except LedgerError as exc:
                return HTTPStatus.NOT_FOUND, {"error": "not_found", "detail": str(exc)}
            except ValueError as exc:
                return HTTPStatus.BAD_REQUEST, {"error": "bad_request", "detail": str(exc)}

        if upper_method == "POST" and path in (
            "/api/v1/hydro/recovery/reconcile", "/api/v1/hydro/reconcile",
        ):
            try:
                payload = self._parse_json_body(body) if body else {}
                strategy = str(payload.get("strategy", "auto"))
                auto_publish = bool(payload.get("auto_publish", True))
                tol = payload.get("parity_tolerance")
                max_samples = payload.get("full_recompute_max_samples")
                max_alerts = payload.get("max_stage_alerts")
                rid = payload.get("reconciliation_id")
                result = self.coordinator.reconcile_recovery(
                    strategy=strategy,
                    auto_publish=auto_publish,
                    parity_tolerance=float(tol) if tol is not None else None,
                    full_recompute_max_samples=int(max_samples) if max_samples is not None else None,
                    max_stage_alerts=int(max_alerts) if max_alerts is not None else None,
                    reconciliation_id=str(rid) if rid else None,
                )
                report = result.get("report", {})
                status_code = HTTPStatus.OK if report.get("parity_passed") and report.get("published") else HTTPStatus.UNPROCESSABLE_ENTITY
                return status_code, result
            except (OptimisticLockError, PayloadConflictError) as exc:
                return HTTPStatus.CONFLICT, {"error": "conflict", "detail": str(exc)}
            except (ValueError, LedgerError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": "bad_request", "detail": str(exc)}

        if upper_method == "POST" and path == "/api/v1/hydro/batches":
            try:
                payload = self._parse_json_body(body)
                result = self.coordinator.process_batch(payload)
                return HTTPStatus.OK, result
            except (OptimisticLockError, PayloadConflictError) as exc:
                return HTTPStatus.CONFLICT, {"error": "conflict", "detail": str(exc)}
            except BatchWithdrawnError as exc:
                return HTTPStatus.CONFLICT, {"error": "batch_withdrawn", "withdrawn": True, "detail": str(exc)}
            except StalePolicyError as exc:
                return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "stale_or_gated", "detail": str(exc)}
            except (ValueError, LedgerError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": "bad_request", "detail": str(exc)}

        if upper_method == "POST" and path == "/api/v1/hydro/policies/rollback":
            try:
                payload = self._parse_json_body(body)
                target = str(payload.get("target_version", "")).strip()
                if not target:
                    return HTTPStatus.BAD_REQUEST, {"error": "bad_request", "detail": "target_version is required"}
                exp_rev = payload.get("expected_revision")
                exp_rev_int = int(exp_rev) if exp_rev is not None else None
                result = self.coordinator.rollback_policy(target_version=target, expected_revision=exp_rev_int)
                return HTTPStatus.OK, result
            except OptimisticLockError as exc:
                return HTTPStatus.CONFLICT, {"error": "conflict", "detail": str(exc)}
            except LedgerError as exc:
                return HTTPStatus.NOT_FOUND, {"error": "not_found", "detail": str(exc)}
            except ValueError as exc:
                return HTTPStatus.BAD_REQUEST, {"error": "bad_request", "detail": str(exc)}

        return HTTPStatus.NOT_FOUND, {"error": "not_found", "path": path}

    @staticmethod
    def _parse_json_body(body: bytes) -> dict[str, Any]:
        if not body:
            raise ValueError("request body must not be empty")
        try:
            decoded = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid JSON payload: {exc}") from exc
        if not isinstance(decoded, dict):
            raise ValueError("JSON payload must be an object")
        return decoded


def create_server(host: str, port: int, coordinator: HydroCoordinator) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to HydroApiRouter."""
    router = HydroApiRouter(coordinator)

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            status, payload = router.dispatch(method, self.path, body)
            raw = json.dumps(payload, ensure_ascii=True).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), _Handler)
