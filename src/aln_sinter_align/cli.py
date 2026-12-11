"""Command-line interface for AlN sintering alignment demo, bench, fault-replay, and serve."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from aln_sinter_align.coordinator import AlnSinterCoordinator
from aln_sinter_align.http_api import create_sinter_server
from aln_sinter_align.sinter_parity_bench.facade import SinterParityBench


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser with demo, bench, fault-replay, and serve commands."""
    parser = argparse.ArgumentParser(
        prog="aln_sinter_align",
        description="AlN hot-press sintering axial thermal alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser("demo", help="Run full synthetic AlN sintering pipeline demo")
    demo_cmd.add_argument("--db", default=":memory:", help="Optional SQLite database path")

    bench_cmd = sub.add_parser("bench", help="Run throughput, P95 latency, and tracemalloc benchmark")
    bench_cmd.add_argument("--items", type=int, default=600, help="Number of probe items")
    bench_cmd.add_argument("--batches", type=int, default=12, help="Number of streaming batches")

    replay_cmd = sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Verify five-mode parity, idempotency, locking, retraction, and rollback isolation",
    )
    replay_cmd.add_argument("--seed", type=int, default=9915, help="Deterministic PRNG seed")

    serve_cmd = sub.add_parser("serve", help="Start pure-stdlib HTTP JSON API server")
    serve_cmd.add_argument("--host", default="127.0.0.1", help="Bind host address")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Bind TCP port")
    serve_cmd.add_argument("--db", default=":memory:", help="SQLite WAL database path")
    return parser


def run_cli(argv: Sequence[str] | None = None) -> tuple[int, dict[str, object] | None]:
    """Execute a CLI command and return (exit_code, structured_output_dict)."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        coord = AlnSinterCoordinator(db_path=args.db)
        try:
            report = coord.run_demo_pipeline()
            return (0 if report["parity_passed"] else 1), report
        finally:
            coord.close()

    if args.command == "bench":
        bench = SinterParityBench()
        report = bench.run_benchmark(items=args.items, batches=args.batches).to_dict()
        return (0 if report["linear_memory_ok"] else 1), report

    if args.command in ("fault-replay", "fuzz"):
        bench = SinterParityBench()
        report = bench.run_fault_replay(seed=args.seed).to_dict()
        return (0 if report["all_passed"] else 1), report

    if args.command == "serve":
        coord = AlnSinterCoordinator(db_path=args.db)
        server = create_sinter_server(args.host, args.port, coord)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return 0, None

    return 2, {"error": f"unknown command: {args.command}"}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint printing structured JSON output to stdout."""
    code, payload = run_cli(argv)
    if payload is not None:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
