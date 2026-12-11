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

    mixed_cmd = sub.add_parser(
        "mixed-align",
        aliases=["run", "mixed", "align", "multi-furnace", "mixed-batch"],
        help="Multi-furnace/segment mixed reception parity, mask/late invariance, restart resume, and adaptive packing",
    )
    mixed_cmd.add_argument("--furnaces", type=int, default=3, help="Number of synthetic furnaces")
    mixed_cmd.add_argument("--segments", type=int, default=2, help="Number of sintering segments per furnace")
    mixed_cmd.add_argument("--tiers", type=int, default=8, help="Number of axial tiers per cell")
    mixed_cmd.add_argument("--per-cell", type=int, default=48, help="Samples generated per furnace/segment cell")
    mixed_cmd.add_argument("--chunks", type=int, default=12, help="Concurrent out-of-order chunk count")
    mixed_cmd.add_argument("--workers", type=int, default=6, help="Concurrent submission worker threads")
    mixed_cmd.add_argument("--seed", type=int, default=20261211, help="Deterministic PRNG seed")
    mixed_cmd.add_argument("--no-perf", action="store_true", help="Skip packing/benchmark measurements")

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

    if args.command in (
        "mixed-align", "run", "mixed", "align", "multi-furnace", "mixed-batch",
    ):
        from aln_sinter_align.mixed_scenario import run_mixed_alignment_scenario

        furnace_ids = tuple(f"HPF-{i + 1:02d}" for i in range(max(1, args.furnaces)))
        segment_ids = tuple(
            ("HEAT", "RAMP", "SOAK", "COOL")[: max(1, args.segments)]
            if args.segments <= 4
            else tuple(f"SEG{i:02d}" for i in range(args.segments))
        )
        report = run_mixed_alignment_scenario(
            furnaces=furnace_ids,
            segments=segment_ids,
            num_tiers=args.tiers,
            per_cell=args.per_cell,
            seed=args.seed,
            chunk_count=args.chunks,
            workers=args.workers,
            include_perf=not args.no_perf,
        ).to_dict()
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
