"""Unit tests for CLI commands and HTTP API router and server endpoints."""

from __future__ import annotations

import json
import threading
import unittest
from urllib.request import urlopen

from aln_sinter_align.cli import run_cli
from aln_sinter_align.coordinator import AlnSinterCoordinator
from aln_sinter_align.http_api import SinterHttpRouter, create_sinter_server


def _sample_payload(commit_key: str, shard_id: str = "S0") -> bytes:
    return json.dumps(
        {
            "commit_key": commit_key,
            "shard_id": shard_id,
            "watermark_ms": 100_000,
            "step_commit": True,
            "samples": [
                {
                    "sample_id": f"{commit_key}-1",
                    "tier_id": "T01",
                    "event_ts_ms": 98_000,
                    "temp_c": 1850.4,
                    "ref_temp_c": 1850.0,
                    "ram_mpa": 30.2,
                    "density_ratio": 0.96,
                },
                {
                    "sample_id": f"{commit_key}-2",
                    "tier_id": "T02",
                    "event_ts_ms": 99_000,
                    "temp_c": 1851.1,
                    "ref_temp_c": 1850.0,
                    "ram_mpa": 29.8,
                    "density_ratio": 0.97,
                },
                {
                    "sample_id": f"{commit_key}-pad",
                    "tier_id": "T01",
                    "event_ts_ms": 99_500,
                    "temp_c": 9999.0,
                    "is_spacer_pad": True,
                },
                {
                    "sample_id": f"{commit_key}-fut",
                    "tier_id": "T01",
                    "event_ts_ms": 105_000,
                    "temp_c": 1900.0,
                },
            ],
        }
    ).encode("utf-8")


class TestCliAndHttpApi(unittest.TestCase):
    def test_cli_demo_command_succeeds(self) -> None:
        code, payload = run_cli(["demo"])
        self.assertEqual(code, 0)
        assert payload is not None
        self.assertTrue(payload["parity_passed"])
        self.assertLess(float(payload["parity_max_delta"]), 1e-12)
        self.assertIn("T06", payload["isolated_tiers"])

    def test_cli_bench_and_fault_replay_succeed(self) -> None:
        code_b, bench_out = run_cli(["bench", "--items", "80", "--batches", "4"])
        self.assertEqual(code_b, 0)
        assert bench_out is not None
        self.assertTrue(bench_out["linear_memory_ok"])

        code_r, replay_out = run_cli(["fault-replay", "--seed", "9915"])
        self.assertEqual(code_r, 0)
        assert replay_out is not None
        self.assertTrue(replay_out["all_passed"])

    def test_http_healthz_routes_and_404(self) -> None:
        coord = AlnSinterCoordinator(":memory:")
        try:
            router = SinterHttpRouter(coord)
            st_h, body_h = router.dispatch("GET", "/healthz")
            self.assertEqual(st_h, 200)
            self.assertEqual(body_h["status"], "ok")

            st_r, body_r = router.dispatch("GET", "/routes")
            self.assertEqual(st_r, 200)
            paths = {r["path"] for r in body_r["routes"]}
            self.assertIn("/api/v1/sinter/stacks", paths)
            self.assertIn("/api/v1/sinter/rollback", paths)

            st_404, body_404 = router.dispatch("GET", "/api/v1/sinter/unknown")
            self.assertEqual(st_404, 404)
            self.assertEqual(body_404["error"], "not_found")
        finally:
            coord.close()

    def test_http_stacks_state_and_idempotent_replay(self) -> None:
        coord = AlnSinterCoordinator(":memory:")
        try:
            router = SinterHttpRouter(coord)
            raw = _sample_payload("http-ck-1", shard_id="S0")
            st1, b1 = router.dispatch("POST", "/api/v1/sinter/stacks", raw)
            self.assertEqual(st1, 200)
            self.assertFalse(b1["idempotent_replay"])
            self.assertEqual(b1["active_count"], 2)
            self.assertEqual(b1["masked_count"], 1)
            self.assertEqual(b1["future_quarantined"], 1)

            st2, b2 = router.dispatch("POST", "/api/v1/sinter/stacks", raw)
            self.assertEqual(st2, 200)
            self.assertTrue(b2["idempotent_replay"])

            st_s, state = router.dispatch("GET", "/api/v1/sinter/state")
            self.assertEqual(st_s, 200)
            self.assertEqual(state["total_active_count"], 2)
        finally:
            coord.close()

    def test_http_audit_and_retract_and_rollback(self) -> None:
        coord = AlnSinterCoordinator(":memory:")
        try:
            router = SinterHttpRouter(coord)
            router.dispatch("POST", "/api/v1/sinter/stacks", _sample_payload("ck-a", "S0"))
            st_a, audit = router.dispatch("GET", "/api/v1/sinter/audit")
            self.assertEqual(st_a, 200)
            self.assertEqual(audit["committed_batches"], 1)
            self.assertTrue(audit["parity_audit"]["passed"])

            ret_body = json.dumps({"action": "retract", "commit_key": "ck-a"}).encode("utf-8")
            st_ret, ret_res = router.dispatch("POST", "/api/v1/sinter/rollback", ret_body)
            self.assertEqual(st_ret, 200)
            self.assertEqual(ret_res["total_active_count"], 0)

            reg_body = json.dumps(
                {"action": "register_version", "version_id": "v2-test", "target_soak_c": 1875.0}
            ).encode("utf-8")
            st_reg, reg_res = router.dispatch("POST", "/api/v1/sinter/rollback", reg_body)
            self.assertEqual(st_reg, 200)
            v2_rev = reg_res["version"]["lock_rev"]

            bad_rb = json.dumps(
                {"action": "rollback", "target_version_id": "v1-soak-1850", "expected_lock_rev": v2_rev + 9}
            ).encode("utf-8")
            st_conf, _ = router.dispatch("POST", "/api/v1/sinter/rollback", bad_rb)
            self.assertEqual(st_conf, 409)

            ok_rb = json.dumps(
                {"action": "rollback", "target_version_id": "v1-soak-1850", "expected_lock_rev": v2_rev}
            ).encode("utf-8")
            st_rb, rb_res = router.dispatch("POST", "/api/v1/sinter/rollback", ok_rb)
            self.assertEqual(st_rb, 200)
            self.assertEqual(rb_res["active_version"]["version_id"], "v1-soak-1850")
        finally:
            coord.close()

    def test_http_bad_json_returns_400(self) -> None:
        coord = AlnSinterCoordinator(":memory:")
        try:
            router = SinterHttpRouter(coord)
            st, body = router.dispatch("POST", "/api/v1/sinter/stacks", b"{not-json")
            self.assertEqual(st, 400)
            self.assertEqual(body["error"], "bad_request")
        finally:
            coord.close()

    def test_http_server_ephemeral_port_smoke(self) -> None:
        coord = AlnSinterCoordinator(":memory:")
        server = create_sinter_server("127.0.0.1", 0, coord)
        port = int(server.server_address[1])
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["service"], "aln_sinter_align")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            coord.close()


if __name__ == "__main__":
    unittest.main()
