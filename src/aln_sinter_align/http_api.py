"""Pure-stdlib HTTP JSON API router and ThreadingHTTPServer for AlN sintering alignment."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from aln_sinter_align.coordinator import AlnSinterCoordinator
from aln_sinter_align.furnace_ver_wal.dto import (
    CommitConflictError,
    OptimisticLockError,
    SinterCurveVersion,
    VersionNotFoundError,
)
from aln_sinter_align.ram_stack_ingest.dto import IngestValidationError

ROUTE_MANIFEST: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service liveness and active curve version"},
    {"method": "GET", "path": "/routes", "description": "List available HTTP endpoints"},
    {"method": "POST", "path": "/api/v1/sinter/stacks", "description": "Submit and align a mixed furnace/segment probe batch (adaptive pack/split)"},
    {"method": "GET", "path": "/api/v1/sinter/state", "description": "Fetch active curve state and tier checkpoints"},
    {"method": "GET", "path": "/api/v1/sinter/cells", "description": "Fetch per-furnace/segment cell deltas and pressure epochs"},
    {"method": "POST", "path": "/api/v1/sinter/flush", "description": "Commit unified per-cell pressure step boundaries for accumulated micro-batches"},
    {"method": "GET", "path": "/api/v1/sinter/audit", "description": "Fetch WAL ledger summary and parity audit"},
    {"method": "POST", "path": "/api/v1/sinter/rollback", "description": "Roll back curve version or retract a commit"},
)


class SinterHttpRouter:
    """Testable pure-Python HTTP request dispatcher backed by AlnSinterCoordinator."""

    def __init__(self, coordinator: AlnSinterCoordinator) -> None:
        self._coordinator = coordinator

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP method/path/body tuple and return (status_code, json_payload)."""
        path = urlparse(raw_path).path.rstrip("/") or "/"
        verb = method.upper()
        try:
            if verb == "GET" and path == "/healthz":
                snap = self._coordinator.get_state_snapshot()
                return HTTPStatus.OK.value, {
                    "status": "ok",
                    "service": "aln_sinter_align",
                    "active_version": snap["active_version"]["version_id"],
                    "lock_rev": snap["active_version"]["lock_rev"],
                }
            if verb == "GET" and path == "/routes":
                return HTTPStatus.OK.value, {"routes": list(ROUTE_MANIFEST)}
            if verb == "GET" and path == "/api/v1/sinter/state":
                return HTTPStatus.OK.value, self._coordinator.get_state_snapshot()
            if verb == "GET" and path == "/api/v1/sinter/cells":
                return HTTPStatus.OK.value, self._coordinator.get_cells_snapshot()
            if verb == "GET" and path == "/api/v1/sinter/audit":
                return HTTPStatus.OK.value, self._coordinator.get_audit_report()
            if verb == "POST" and path == "/api/v1/sinter/stacks":
                payload = self._decode_json(body)
                return self._handle_post_stacks(payload)
            if verb == "POST" and path == "/api/v1/sinter/flush":
                payload = self._decode_json(body)
                cells = payload.get("cell_keys")
                result = self._coordinator.flush_press_steps(
                    cell_keys=list(cells) if isinstance(cells, list) else None
                )
                return HTTPStatus.OK.value, result
            if verb == "POST" and path == "/api/v1/sinter/rollback":
                payload = self._decode_json(body)
                return self._handle_post_rollback(payload)
            return HTTPStatus.NOT_FOUND.value, {
                "error": "not_found",
                "method": verb,
                "path": path,
            }
        except (IngestValidationError, ValueError, KeyError) as exc:
            if isinstance(exc, VersionNotFoundError):
                return HTTPStatus.NOT_FOUND.value, {"error": "not_found", "detail": str(exc)}
            return HTTPStatus.BAD_REQUEST.value, {"error": "bad_request", "detail": str(exc)}
        except (OptimisticLockError, CommitConflictError) as exc:
            return HTTPStatus.CONFLICT.value, {"error": "conflict", "detail": str(exc)}

    def _decode_json(self, body: bytes) -> dict[str, Any]:
        if not body:
            return {}
        try:
            decoded = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid JSON payload: {exc}") from exc
        if not isinstance(decoded, dict):
            raise ValueError("JSON request body must be an object")
        return decoded

    def _handle_post_stacks(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        samples = payload.get("samples")
        if not isinstance(samples, list):
            raise ValueError("field 'samples' must be a JSON list")
        commit_key = str(payload.get("commit_key", "")).strip()
        if not commit_key:
            raise ValueError("field 'commit_key' is required")
        shard_id = str(payload.get("shard_id", "S0"))
        wm_raw = payload.get("watermark_ms")
        watermark_ms = int(wm_raw) if wm_raw is not None else None
        step_commit = bool(payload.get("step_commit", True))
        force_split = bool(payload.get("force_split", payload.get("split_by_furnace", False)))
        auto_pack = bool(payload.get("auto_pack", True))
        if auto_pack:
            result = self._coordinator.submit_incoming(
                samples=samples,
                commit_key=commit_key,
                shard_id=shard_id,
                watermark_ms=watermark_ms,
                step_commit=step_commit,
                force_split=force_split,
            )
        else:
            result = self._coordinator.process_stack_batch(
                samples=samples,
                commit_key=commit_key,
                shard_id=shard_id,
                watermark_ms=watermark_ms,
                step_commit=step_commit,
            )
        return HTTPStatus.OK.value, result

    def _handle_post_rollback(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        action = str(payload.get("action", "rollback")).strip()
        if action == "register_version":
            version = SinterCurveVersion(
                version_id=str(payload["version_id"]),
                curve_name=str(payload.get("curve_name", payload["version_id"])),
                target_soak_c=float(payload.get("target_soak_c", 1850.0)),
                base_press_mpa=float(payload.get("base_press_mpa", 30.0)),
                lr_step=float(payload.get("lr_step", 0.25)),
                grad_clip_norm=float(payload.get("grad_clip_norm", 2.5)),
                decay_rate=float(payload.get("decay_rate", 0.96)),
                drift_scale_temp=float(payload.get("drift_scale_temp", 1.5)),
                drift_limit_z=float(payload.get("drift_limit_z", 3.0)),
                parent_version_id=payload.get("parent_version_id"),
            )
            exp_rev = payload.get("expected_lock_rev")
            saved = self._coordinator.register_curve_version(
                version,
                activate=bool(payload.get("activate", True)),
                expected_lock_rev=int(exp_rev) if exp_rev is not None else None,
            )
            return HTTPStatus.OK.value, {"action": "register_version", "version": saved}

        exp_raw = payload.get("expected_lock_rev")
        result = self._coordinator.rollback_or_retract(
            action=action,
            target_version_id=payload.get("target_version_id"),
            commit_key=payload.get("commit_key"),
            expected_lock_rev=int(exp_raw) if exp_raw is not None else None,
        )
        return HTTPStatus.OK.value, result


def create_sinter_server(
    host: str,
    port: int,
    coordinator: AlnSinterCoordinator,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to host:port using SinterHttpRouter."""
    router = SinterHttpRouter(coordinator)

    class _SinterRequestHandler(BaseHTTPRequestHandler):
        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            status, payload = router.dispatch(method, self.path, body)
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

        def log_message(self, format: str, *args: object) -> None:
            return

    return ThreadingHTTPServer((host, port), _SinterRequestHandler)
