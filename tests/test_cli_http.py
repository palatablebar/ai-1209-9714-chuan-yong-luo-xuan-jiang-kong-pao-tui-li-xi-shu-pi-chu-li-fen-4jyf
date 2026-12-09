from dataclasses import asdict
import io
import json
from contextlib import redirect_stdout
import threading
import unittest
import urllib.request

from prop_cav_reduce.cli import main as cli_main
from prop_cav_reduce.coordinator import HydroCoordinator
from prop_cav_reduce.http_api import HydroApiRouter, create_server
from prop_cav_reduce.prop_parity_suite import generate_synthetic_tunnel_runs


class TestCliAndHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = HydroCoordinator(":memory:")
        self.router = HydroApiRouter(self.coord)

    def tearDown(self) -> None:
        self.coord.close()

    def test_http_healthz_routes_state_and_404(self) -> None:
        status, health = self.router.dispatch("GET", "/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")

        status, routes = self.router.dispatch("GET", "/routes")
        self.assertEqual(status, 200)
        self.assertIn("POST /api/v1/hydro/batches", routes["routes"])

        status, state = self.router.dispatch("GET", "/api/v1/hydro/state")
        self.assertEqual(status, 200)
        self.assertEqual(state["active_policy"]["policy_version"], "v1.0-baseline")

        status, missing = self.router.dispatch("GET", "/unknown/endpoint")
        self.assertEqual(status, 404)
        self.assertEqual(missing["error"], "not_found")

    def test_http_batch_commit_idempotency_and_conflict(self) -> None:
        samples = [asdict(s) for s in generate_synthetic_tunnel_runs(16, seed=4, include_padding=True)]
        payload = {
            "batch_id": "HTTP-B1",
            "policy_version": "v1.0-baseline",
            "expected_revision": 1,
            "batch_size": 4,
            "samples": samples,
        }
        raw = json.dumps(payload).encode("utf-8")
        status, body = self.router.dispatch("POST", "/api/v1/hydro/batches", raw)
        self.assertEqual(status, 200)
        self.assertFalse(body["receipt"]["deduplicated"])
        self.assertEqual(body["receipt"]["revision"], 2)

        status2, body2 = self.router.dispatch("POST", "/api/v1/hydro/batches", raw)
        self.assertEqual(status2, 200)
        self.assertTrue(body2["receipt"]["deduplicated"])

        stale_payload = json.dumps({**payload, "batch_id": "HTTP-B2", "expected_revision": 1}).encode("utf-8")
        status3, err = self.router.dispatch("POST", "/api/v1/hydro/batches", stale_payload)
        self.assertEqual(status3, 409)
        self.assertEqual(err["error"], "conflict")

    def test_http_rollback_and_audit_endpoint(self) -> None:
        self.coord.ledger.activate_policy("v2.0-high-cav", expected_revision=1)
        samples = [asdict(s) for s in generate_synthetic_tunnel_runs(12, seed=6, include_padding=False)]
        b_body = json.dumps(
            {"batch_id": "HTTP-V2", "policy_version": "v2.0-high-cav", "expected_revision": 2, "samples": samples}
        ).encode("utf-8")
        st_b, _ = self.router.dispatch("POST", "/api/v1/hydro/batches", b_body)
        self.assertEqual(st_b, 200)

        rb_body = json.dumps({"target_version": "v1.0-baseline", "expected_revision": 3}).encode("utf-8")
        st_rb, rb_res = self.router.dispatch("POST", "/api/v1/hydro/policies/rollback", rb_body)
        self.assertEqual(st_rb, 200)
        self.assertEqual(rb_res["rollback"]["frozen_batches"], 1)

        st_aud, aud = self.router.dispatch("GET", "/api/v1/hydro/audit")
        self.assertEqual(st_aud, 200)
        self.assertTrue(any(row["status"] == "FROZEN" for row in aud["batches"]))

    def test_live_ephemeral_server_smoke(self) -> None:
        server = create_server("127.0.0.1", 0, self.coord)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 200)
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_cli_demo_and_bench_commands(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_out = json.loads(buf_demo.getvalue())
        self.assertTrue(demo_out["five_way_parity"]["passed"])

        buf_bench = io.StringIO()
        with redirect_stdout(buf_bench):
            rc_bench = cli_main(["bench", "--items", "60", "--batch-size", "15"])
        self.assertEqual(rc_bench, 0)
        bench_out = json.loads(buf_bench.getvalue())
        self.assertEqual(bench_out["items"], 60)

    def test_cli_fault_replay_and_fuzz_alias(self) -> None:
        for cmd in ("fault-replay", "fuzz"):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main([cmd])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["all_passed"])
