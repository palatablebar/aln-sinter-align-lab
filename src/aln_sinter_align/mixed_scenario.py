"""End-to-end multi-furnace / multi-segment mixed alignment scenario.

This application-level driver exercises the acceptance axes from the task
statement in one deterministic, self-verifying run:

1. Mixed reception of several furnaces x sintering segments matches each
   cell's standalone whole-batch temperature delta and pressure exactly.
2. Spacer pads, broken thermocouples, sentinel/NaN faults, and overdue
   arrivals contribute zero and leave the deltas unchanged.
3. Concurrent out-of-order chunk collection followed by process restart and
   resume reproduces the uninterrupted run (WAL checkpoints + press epochs).
4. The adaptive packer decides mixed-pack vs per-cell split, and the streaming
   path keeps latency and linear peak-memory within the baseline guardrails.
"""

from __future__ import annotations

import math
import os
import random
import tempfile
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Sequence

from aln_sinter_align.coordinator import AlnSinterCoordinator
from aln_sinter_align.furnace_ver_wal.dto import SinterCurveVersion
from aln_sinter_align.grain_drift_fence.facade import GrainDriftMonitor
from aln_sinter_align.press_curve_step.facade import CellPressRegistry, PressCurveController
from aln_sinter_align.ram_stack_ingest.dto import (
    AxialProbeSample,
    CellCoordinate,
    IngestPolicy,
    ProbeStatus,
)
from aln_sinter_align.ram_stack_ingest.facade import (
    AdaptivePackPlanner,
    RamStackIngestor,
    sample_cell_coordinate,
)
from aln_sinter_align.sinter_parity_bench.facade import SinterParityBench
from aln_sinter_align.sinter_tier_fold.facade import AxialFoldEngine, CellFoldRegistry

TOLERANCE = 1e-12
DEFAULT_WATERMARK_MS = 1_700_000_100_000
DEFAULT_VERSION = SinterCurveVersion(version_id="v1-soak-1850", curve_name="AlN-Standard-1850C-30MPa")


# --------------------------------------------------------------------------- dataset
@dataclass(frozen=True, slots=True)
class MixedDataset:
    good_samples: tuple[AxialProbeSample, ...]
    polluted_samples: tuple[AxialProbeSample, ...]
    cell_samples: dict[CellCoordinate, list[AxialProbeSample]]
    pollution_records: tuple[AxialProbeSample, ...]
    coordinates: tuple[CellCoordinate, ...]


def _cell_base_temp(furnace_index: int, segment_index: int, segments: Sequence[str]) -> float:
    segment_bases = {"HEAT": 1820.0, "RAMP": 1832.0, "SOAK": 1850.0, "COOL": 1838.0}
    seg = segments[segment_index]
    base = segment_bases.get(seg, 1840.0 + 8.0 * segment_index)
    furnace_offsets = (0.0, 4.0, -3.0, 2.5, -1.5)
    return base + furnace_offsets[furnace_index % len(furnace_offsets)]


def generate_multi_furnace_dataset(
    furnaces: Sequence[str] = ("HPF-01", "HPF-02", "HPF-03"),
    segments: Sequence[str] = ("HEAT", "SOAK"),
    num_tiers: int = 8,
    per_cell: int = 48,
    watermark_ms: int = DEFAULT_WATERMARK_MS,
    seed: int = 20261211,
    include_pollution: bool = True,
) -> MixedDataset:
    """Generate deterministic distinct-baseline samples for every furnace/segment cell."""
    rng = random.Random(seed)
    tiers = [f"T{i:02d}" for i in range(1, num_tiers + 1)]
    cell_samples: dict[CellCoordinate, list[AxialProbeSample]] = {}
    good: list[AxialProbeSample] = []
    coordinates: list[CellCoordinate] = []
    serial = 0

    for fi, furnace in enumerate(furnaces):
        for si, segment in enumerate(segments):
            coord = CellCoordinate(furnace, segment)
            coordinates.append(coord)
            base = _cell_base_temp(fi, si, segments)
            bucket: list[AxialProbeSample] = []
            for i in range(per_cell):
                tier = tiers[i % num_tiers]
                tidx = int(tier[1:]) - 1
                slope = (tidx - (num_tiers - 1) / 2.0) * 0.55
                temp = base + slope + rng.uniform(-0.25, 0.25)
                ts = watermark_ms - rng.randint(0, 20_000)
                sample = AxialProbeSample(
                    sample_id=f"MF-{serial:06d}",
                    furnace_id=furnace,
                    shard_id=f"S{i % 4}",
                    tier_id=tier,
                    event_ts_ms=ts,
                    temp_c=temp,
                    ref_temp_c=base,
                    ram_mpa=30.0 + rng.uniform(-1.0, 1.0),
                    density_ratio=min(0.999, max(0.82, 0.965 + rng.uniform(-0.015, 0.015))),
                    segment_id=segment,
                )
                serial += 1
                bucket.append(sample)
                good.append(sample)
            cell_samples[coord] = bucket

    pollution: list[AxialProbeSample] = []
    if include_pollution:
        pad_idx = open_idx = fault_idx = sent_idx = late_idx = future_idx = 0
        for coord in coordinates:
            for tier in tiers[: max(2, num_tiers // 4)]:
                pollution.append(
                    AxialProbeSample(
                        sample_id=f"POL-PAD-{pad_idx:04d}", furnace_id=coord.furnace_id,
                        shard_id="SPAD", tier_id=tier,
                        event_ts_ms=watermark_ms - 1_000 - pad_idx,
                        temp_c=9999.0, ref_temp_c=1850.0, ram_mpa=0.0, density_ratio=0.0,
                        is_spacer_pad=True, probe_status=ProbeStatus.PAD.value,
                        segment_id=coord.segment_id,
                    )
                )
                pad_idx += 1
                pollution.append(
                    AxialProbeSample(
                        sample_id=f"POL-OPEN-{open_idx:04d}", furnace_id=coord.furnace_id,
                        shard_id="SFAULT", tier_id=tier,
                        event_ts_ms=watermark_ms - 2_000 - open_idx,
                        temp_c=1850.0, ref_temp_c=1850.0, ram_mpa=30.0, density_ratio=0.96,
                        probe_status=ProbeStatus.OPEN_TC.value, segment_id=coord.segment_id,
                    )
                )
                open_idx += 1
                pollution.append(
                    AxialProbeSample(
                        sample_id=f"POL-FAULT-{fault_idx:04d}", furnace_id=coord.furnace_id,
                        shard_id="SFAULT", tier_id=tier,
                        event_ts_ms=watermark_ms - 3_000 - fault_idx,
                        temp_c=math.nan, ref_temp_c=1850.0, ram_mpa=30.0, density_ratio=0.96,
                        probe_status=ProbeStatus.FAULT.value, segment_id=coord.segment_id,
                    )
                )
                fault_idx += 1
                pollution.append(
                    AxialProbeSample(
                        sample_id=f"POL-SENT-{sent_idx:04d}", furnace_id=coord.furnace_id,
                        shard_id="SSENT", tier_id=tier,
                        event_ts_ms=watermark_ms - 4_000 - sent_idx,
                        temp_c=-999.0, ref_temp_c=1850.0, ram_mpa=30.0, density_ratio=0.96,
                        segment_id=coord.segment_id,
                    )
                )
                sent_idx += 1
                # Overdue arrival: valid-looking but far beyond max_lateness_ms.
                pollution.append(
                    AxialProbeSample(
                        sample_id=f"POL-LATE-{late_idx:04d}", furnace_id=coord.furnace_id,
                        shard_id="SLATE", tier_id=tier,
                        event_ts_ms=watermark_ms - 120_000 - late_idx * 1000,
                        temp_c=1999.0 + late_idx * 0.01, ref_temp_c=1850.0,
                        ram_mpa=99.0, density_ratio=0.10, segment_id=coord.segment_id,
                    )
                )
                late_idx += 1
        # A couple of future-window samples per dataset (causal quarantine).
        for i, coord in enumerate(coordinates[:2]):
            pollution.append(
                AxialProbeSample(
                    sample_id=f"POL-FUT-{future_idx:04d}", furnace_id=coord.furnace_id,
                    shard_id="SFUT", tier_id=f"T0{1 + i}",
                    event_ts_ms=watermark_ms + 8_000 + future_idx,
                    temp_c=2050.0, ref_temp_c=1850.0, ram_mpa=30.0, density_ratio=0.96,
                    segment_id=coord.segment_id,
                )
            )
            future_idx += 1

    polluted = tuple(good) + tuple(pollution)
    return MixedDataset(
        good_samples=tuple(good),
        polluted_samples=polluted,
        cell_samples=cell_samples,
        pollution_records=tuple(pollution),
        coordinates=tuple(coordinates),
    )


# --------------------------------------------------------------------------- references
@dataclass(frozen=True, slots=True)
class CellReference:
    coordinate: CellCoordinate
    digest: str
    press_mpa: float
    soak_trim_c: float
    step_count: int
    isolated_tiers: tuple[str, ...]
    mean_by_tier: dict[str, float]
    delta_by_tier: dict[str, float]
    var_by_tier: dict[str, float]
    ram_by_tier: dict[str, float]
    density_by_tier: dict[str, float]


def compute_cell_reference(
    coordinate: CellCoordinate,
    cell_samples: Sequence[AxialProbeSample],
    watermark_ms: int = DEFAULT_WATERMARK_MS,
    version: SinterCurveVersion | None = None,
) -> CellReference:
    """Run one cell's complete batch through the canonical single-furnace path."""
    ver = version or DEFAULT_VERSION
    policy = IngestPolicy(segment_isolation_mode="cell", exclude_late=True)
    ing = RamStackIngestor(policy).ingest(cell_samples, watermark_ms=watermark_ms)
    records = ing.active_records + ing.masked_records
    engine = AxialFoldEngine()
    delta = engine.fold_records_to_delta(records, "whole-batch", ver.version_id, cell=coordinate)
    summary = engine.apply_delta(delta)
    drift = GrainDriftMonitor(ver).evaluate_stack(summary, ver)
    press = PressCurveController(ver)
    press.accumulate_delta(delta, ver, excluded_tiers=frozenset(drift.isolated_tiers))
    receipt = press.apply_accumulated_step(ver)
    return CellReference(
        coordinate=coordinate,
        digest=summary.canonical_digest,
        press_mpa=receipt.press_setpoint_mpa,
        soak_trim_c=receipt.soak_trim_c,
        step_count=receipt.step_index,
        isolated_tiers=tuple(drift.isolated_tiers),
        mean_by_tier={t: r.mean_temp_c for t, r in summary.tier_results.items()},
        delta_by_tier={t: r.axial_delta_c for t, r in summary.tier_results.items()},
        var_by_tier={t: r.temp_variance_c2 for t, r in summary.tier_results.items()},
        ram_by_tier={t: r.mean_ram_mpa for t, r in summary.tier_results.items()},
        density_by_tier={t: r.mean_density for t, r in summary.tier_results.items()},
    )


def _cell_diff_vs_reference(cells: Mapping[str, Any], refs: Mapping[str, CellReference]) -> float:
    worst = 0.0
    for key, ref in refs.items():
        cell = cells[key]
        for tid, mean in ref.mean_by_tier.items():
            got = cell["tiers"][tid]
            worst = max(worst, abs(got["mean_temp_c"] - mean))
            worst = max(worst, abs(got["temp_variance_c2"] - ref.var_by_tier[tid]))
            worst = max(worst, abs(got["axial_delta_c"] - ref.delta_by_tier[tid]))
            worst = max(worst, abs(got["mean_ram_mpa"] - ref.ram_by_tier[tid]))
            worst = max(worst, abs(got["mean_density"] - ref.density_by_tier[tid]))
        worst = max(worst, abs(cell["press_state"]["press_setpoint_mpa"] - ref.press_mpa))
        worst = max(worst, abs(cell["press_state"]["soak_trim_c"] - ref.soak_trim_c))
    return worst


def _cell_diff_between_snapshots(a: Mapping[str, Any], b: Mapping[str, Any]) -> float:
    worst = 0.0
    for key, cell_a in a.items():
        cell_b = b[key]
        for tid, tier_a in cell_a["tiers"].items():
            tier_b = cell_b["tiers"][tid]
            for field in ("mean_temp_c", "temp_variance_c2", "axial_delta_c", "mean_ram_mpa", "mean_density"):
                worst = max(worst, abs(tier_a[field] - tier_b[field]))
        pa = cell_a["press_state"]
        pb = cell_b["press_state"]
        for field in ("press_setpoint_mpa", "soak_trim_c", "step_count"):
            worst = max(worst, abs(float(pa[field]) - float(pb[field])))
    return worst


def _chunk_indices(total: int, chunk_count: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    order = list(range(total))
    rng.shuffle(order)
    chunks: list[list[int]] = [[] for _ in range(chunk_count)]
    for i, idx in enumerate(order):
        chunks[i % chunk_count].append(idx)
    return [sorted(c) for c in chunks if c]


# --------------------------------------------------------------------------- packing perf
def _measure_packing_path(items: int, num_cells: int, batches: int, split_by_cell: bool) -> dict[str, Any]:
    wm = DEFAULT_WATERMARK_MS
    ver = DEFAULT_VERSION
    rng = random.Random(551 + items)
    samples: list[AxialProbeSample] = []
    for i in range(items):
        cell_idx = i % num_cells
        furnace = f"HPF-{cell_idx + 1:02d}"
        segment = "SOAK" if (i // num_cells) % 2 == 0 else "HEAT"
        tier = f"T{(i % 8) + 1:02d}"
        samples.append(
            AxialProbeSample(
                sample_id=f"PK-{i:06d}", furnace_id=furnace, shard_id=f"S{i % 4}",
                tier_id=tier, event_ts_ms=wm - rng.randint(0, 20_000),
                temp_c=1850.0 + (i % 8 - 3.5) * 0.5 + rng.uniform(-0.3, 0.3),
                ref_temp_c=1850.0, ram_mpa=30.0 + rng.uniform(-1, 1),
                density_ratio=0.96 + rng.uniform(-0.02, 0.02), segment_id=segment,
            )
        )
    chunk_size = max(1, items // max(1, batches))
    chunks = [samples[i : i + chunk_size] for i in range(0, items, chunk_size)]

    ingestor = RamStackIngestor(IngestPolicy(exclude_late=True))
    latencies: list[float] = []
    tracemalloc.start()
    t_start = time.perf_counter()

    registry = CellFoldRegistry()
    press = CellPressRegistry(ver)
    planner = AdaptivePackPlanner()
    for b_idx, chunk in enumerate(chunks):
        t0 = time.perf_counter()
        decision = planner.plan(chunk)
        ing = ingestor.ingest(chunk, watermark_ms=wm)
        records = ing.active_records + ing.masked_records
        groups: dict[CellCoordinate, list[Any]] = {}
        for rec in records:
            groups.setdefault(sample_cell_coordinate(rec.sample), []).append(rec)
        if split_by_cell:
            for coord, recs in sorted(groups.items(), key=lambda kv: kv[0].key):
                delta = registry.fold_delta(coord, recs, f"P{b_idx}", ver.version_id)
                summary = registry.apply_delta(delta)
                press.accumulate(coord.key, delta, ver)
        else:
            deltas = [
                registry.fold_delta(coord, recs, f"P{b_idx}", ver.version_id)
                for coord, recs in sorted(groups.items(), key=lambda kv: kv[0].key)
            ]
            registry.apply_bundle(registry.build_bundle(ver.version_id, deltas))
            for delta in deltas:
                press.accumulate(delta.cell_key, delta, ver)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        planner.observe_latency_ms(latencies[-1])
    for key in registry.cell_keys():
        press.apply_step(key, ver)
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    _current, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    latencies.sort()
    p95 = latencies[min(len(latencies) - 1, int(0.95 * (len(latencies) - 1)))]
    return {
        "items": items,
        "batches": len(chunks),
        "split_by_cell": split_by_cell,
        "elapsed_ms": round(elapsed_ms, 3),
        "throughput_items_per_sec": round(items / max(elapsed_ms / 1000.0, 1e-6), 1),
        "p95_batch_latency_ms": round(p95, 4),
        "peak_mem_kib": round(peak_bytes / 1024.0, 2),
        "decisions": planner.summarize_decisions(),
    }


def run_packing_benchmark(items: int = 480, num_cells: int = 6, batches: int = 12) -> dict[str, Any]:
    adaptive = _measure_packing_path(items, num_cells, batches, False)
    naive = _measure_packing_path(items, num_cells, batches, True)
    double = _measure_packing_path(items * 2, num_cells * 2, batches * 2, False)
    ratio = double["peak_mem_kib"] / max(adaptive["peak_mem_kib"], 1.0)
    linear_ok = ratio <= 2.6
    latency_held = adaptive["p95_batch_latency_ms"] <= 50.0
    throughput_held = adaptive["throughput_items_per_sec"] >= 1000.0
    return {
        "adaptive_mixed_pack": adaptive,
        "naive_per_cell_split": naive,
        "double_scale": double,
        "memory_growth_ratio": round(ratio, 3),
        "linear_memory_ok": linear_ok,
        "latency_baseline_held": latency_held,
        "throughput_baseline_held": throughput_held,
        "adaptive_no_slower_than_split": adaptive["elapsed_ms"] <= naive["elapsed_ms"] * 1.5 + 1.0,
        "baseline_held": linear_ok and latency_held and throughput_held,
    }


# --------------------------------------------------------------------------- report
@dataclass(frozen=True, slots=True)
class MixedAlignmentReport:
    all_passed: bool
    cell_count: int
    sample_count: int
    pollution_count: int
    cells: dict[str, Any] = field(default_factory=dict)
    one_shot_max_delta: float = math.inf
    one_shot_passed: bool = False
    mask_invariance_max_delta: float = math.inf
    mask_invariance_passed: bool = False
    concurrent_max_delta: float = math.inf
    concurrent_passed: bool = False
    restart_max_delta: float = math.inf
    restart_passed: bool = False
    restart_vs_whole_max_delta: float = math.inf
    restart_vs_whole_passed: bool = False
    idempotent_resume_ok: bool = False
    packing_decisions: dict[str, int] = field(default_factory=dict)
    packing_benchmark: dict[str, Any] = field(default_factory=dict)
    legacy_baseline: dict[str, Any] = field(default_factory=dict)
    checks: dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_passed": self.all_passed,
            "cell_count": self.cell_count,
            "sample_count": self.sample_count,
            "pollution_count": self.pollution_count,
            "tolerance": TOLERANCE,
            "one_shot_max_delta": self.one_shot_max_delta,
            "one_shot_passed": self.one_shot_passed,
            "mask_invariance_max_delta": self.mask_invariance_max_delta,
            "mask_invariance_passed": self.mask_invariance_passed,
            "concurrent_max_delta": self.concurrent_max_delta,
            "concurrent_passed": self.concurrent_passed,
            "restart_max_delta": self.restart_max_delta,
            "restart_passed": self.restart_passed,
            "restart_vs_whole_max_delta": self.restart_vs_whole_max_delta,
            "restart_vs_whole_passed": self.restart_vs_whole_passed,
            "idempotent_resume_ok": self.idempotent_resume_ok,
            "packing_decisions": self.packing_decisions,
            "packing_benchmark": self.packing_benchmark,
            "legacy_baseline": self.legacy_baseline,
            "checks": self.checks,
            "cells": self.cells,
        }


def _run_concurrent_chunks(
    coord: AlnSinterCoordinator,
    chunks: Sequence[Sequence[AxialProbeSample]],
    key_prefix: str,
    workers: int,
    step_commit: bool = False,
    index_offset: int = 0,
) -> list[dict[str, Any]]:
    results: list[Any] = [None] * len(chunks)
    errors: list[BaseException] = []

    def _submit(idx: int, chunk: Sequence[AxialProbeSample]) -> None:
        try:
            results[idx] = coord.process_stack_batch(
                samples=list(chunk),
                commit_key=f"{key_prefix}-{index_offset + idx:03d}",
                shard_id=f"C{(index_offset + idx) % 4}",
                watermark_ms=DEFAULT_WATERMARK_MS,
                step_commit=step_commit,
            )
        except BaseException as exc:  # captured for the main thread
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(_submit, i, chunk) for i, chunk in enumerate(chunks)]
        for fut in futures:
            fut.result()
    if errors:
        raise errors[0]
    return [r for r in results if r is not None]


def run_mixed_alignment_scenario(
    furnaces: Sequence[str] = ("HPF-01", "HPF-02", "HPF-03"),
    segments: Sequence[str] = ("HEAT", "SOAK"),
    num_tiers: int = 8,
    per_cell: int = 48,
    seed: int = 20261211,
    chunk_count: int = 12,
    workers: int = 6,
    db_dir: str | None = None,
    include_perf: bool = True,
) -> MixedAlignmentReport:
    """Run the full deterministic mixed-alignment acceptance scenario."""
    dataset = generate_multi_furnace_dataset(
        furnaces=furnaces, segments=segments, num_tiers=num_tiers,
        per_cell=per_cell, seed=seed,
    )
    refs = {
        coord.key: compute_cell_reference(coord, dataset.cell_samples[coord])
        for coord in dataset.coordinates
    }

    own_dir = db_dir is None
    work_dir = db_dir or tempfile.mkdtemp(prefix="aln-mixed-align-")
    checks: dict[str, bool] = {}
    try:
        # ---- Axis 1: one mixed batch vs per-cell whole-batch references ----
        oneshot_db = os.path.join(work_dir, "oneshot.db")
        c1 = AlnSinterCoordinator(oneshot_db)
        try:
            r1 = c1.process_stack_batch(
                samples=list(dataset.good_samples),
                commit_key="mixed-oneshot",
                shard_id="MIX",
                watermark_ms=DEFAULT_WATERMARK_MS,
                step_commit=True,
            )
            s1 = c1.get_state_snapshot()
        finally:
            c1.close()
        one_shot_delta = _cell_diff_vs_reference(s1["cells"], refs)
        one_shot_ok = one_shot_delta <= TOLERANCE
        checks["one_shot_cell_parity"] = one_shot_ok

        # ---- Axis 2: pollution (pads / broken TC / sentinels / overdue) ----
        poll_db = os.path.join(work_dir, "polluted.db")
        c2 = AlnSinterCoordinator(poll_db)
        try:
            r2 = c2.process_stack_batch(
                samples=list(dataset.polluted_samples),
                commit_key="mixed-polluted",
                shard_id="MIX",
                watermark_ms=DEFAULT_WATERMARK_MS,
                step_commit=True,
            )
            s2 = c2.get_state_snapshot()
        finally:
            c2.close()
        poll_delta = _cell_diff_vs_reference(s2["cells"], refs)
        poll_ok = poll_delta <= TOLERANCE
        checks["mask_and_overdue_invariance"] = poll_ok
        checks["overdue_records_excluded"] = r2.get("overdue_count", 0) > 0
        checks["pollution_masked_count"] = r2.get("masked_count", 0) >= len(dataset.pollution_records) - 2 * len(dataset.coordinates)

        # ---- Axis 3a: concurrent out-of-order chunks, uninterrupted ----
        chunk_index_groups = _chunk_indices(len(dataset.good_samples), chunk_count, seed + 101)
        good_list = list(dataset.good_samples)
        chunks = [[good_list[i] for i in idx_group] for idx_group in chunk_index_groups]

        conc_db = os.path.join(work_dir, "concurrent.db")
        c3 = AlnSinterCoordinator(conc_db)
        try:
            _run_concurrent_chunks(c3, chunks, "cc", workers=workers, step_commit=False)
            c3.flush_press_steps()
            s3 = c3.get_state_snapshot()
        finally:
            c3.close()
        conc_delta = _cell_diff_between_snapshots(s3["cells"], s1["cells"])
        conc_vs_whole = _cell_diff_vs_reference(s3["cells"], refs)
        conc_ok = conc_delta <= TOLERANCE and conc_vs_whole <= TOLERANCE
        checks["concurrent_out_of_order_parity"] = conc_ok

        # ---- Axis 3b: interrupted after first half, restart and resume ----
        restart_db = os.path.join(work_dir, "restart.db")
        mid = max(1, len(chunks) // 2)
        c4 = AlnSinterCoordinator(restart_db)
        try:
            _run_concurrent_chunks(c4, chunks[:mid], "rs", workers=workers, step_commit=False)
        finally:
            c4.close()  # simulate process interruption; WAL + checkpoints are durable

        c5 = AlnSinterCoordinator(restart_db)
        try:
            _run_concurrent_chunks(
                c5, chunks[mid:], "rs", workers=workers, step_commit=False, index_offset=mid
            )
            c5.flush_press_steps()
            s5 = c5.get_state_snapshot()
            # Idempotent re-delivery of an already committed chunk after restart.
            replay = c5.process_stack_batch(
                samples=list(chunks[0]),
                commit_key="rs-000",
                shard_id=f"C{0 % 4}",
                watermark_ms=DEFAULT_WATERMARK_MS,
                step_commit=False,
            )
            resume_ok = bool(replay.get("idempotent_replay"))
            s5_after = c5.get_state_snapshot()
            digest_unchanged = s5_after["checkpoint_digest"] == s5["checkpoint_digest"]
        finally:
            c5.close()
        restart_delta = _cell_diff_between_snapshots(s5["cells"], s3["cells"])
        restart_vs_whole = _cell_diff_vs_reference(s5["cells"], refs)
        restart_ok = restart_delta <= TOLERANCE
        restart_whole_ok = restart_vs_whole <= TOLERANCE
        checks["restart_resume_matches_uninterrupted"] = restart_ok
        checks["restart_resume_matches_whole_batch"] = restart_whole_ok
        checks["idempotent_redelivery_after_restart"] = resume_ok and digest_unchanged

        # ---- Axis 4: adaptive packing decisions + performance baseline ----
        planner = AdaptivePackPlanner()
        decision_single = planner.plan(list(dataset.good_samples[:10]), force_split=False)
        mixed_chunk = list(dataset.good_samples[: min(120, len(dataset.good_samples))])
        decision_mixed = planner.plan(mixed_chunk)
        huge_samples = [
            AxialProbeSample(
                sample_id=f"HUGE-{i}", furnace_id=f"HPF-{i % 24:02d}", shard_id="S0",
                tier_id=f"T{(i % 8) + 1:02d}", event_ts_ms=DEFAULT_WATERMARK_MS - 1000,
                temp_c=1850.0 + (i % 8) * 0.1, ref_temp_c=1850.0, ram_mpa=30.0,
                density_ratio=0.96, segment_id=f"SEG{i % 5}",
            )
            for i in range(24 * 12)
        ]
        decision_huge = planner.plan(huge_samples)
        planner.observe_latency_ms(25.0)
        decision_feedback = planner.plan(mixed_chunk, observed_p95_ms=25.0)
        packing_decisions = planner.summarize_decisions()
        packing_checks = {
            "single_cell_decision": decision_single.action == "single_cell",
            "mixed_pack_decision": decision_mixed.action == "mixed_pack",
            "oversized_split_decision": decision_huge.action == "split_by_cell",
            "latency_feedback_split": decision_feedback.action == "split_by_cell",
        }
        checks.update(packing_checks)

        packing_benchmark: dict[str, Any] = {}
        legacy_baseline: dict[str, Any] = {}
        if include_perf:
            packing_benchmark = run_packing_benchmark(items=360, num_cells=6, batches=12)
            legacy_baseline = SinterParityBench().run_benchmark(items=300, batches=6).to_dict()
            checks["packing_memory_linear"] = bool(packing_benchmark["linear_memory_ok"])
            checks["packing_latency_held"] = bool(packing_benchmark["latency_baseline_held"])
            checks["packing_throughput_held"] = bool(packing_benchmark["throughput_baseline_held"])

        cells_view = {
            key: {
                "furnace_id": ref.coordinate.furnace_id,
                "segment_id": ref.coordinate.segment_id,
                "whole_batch_press_mpa": ref.press_mpa,
                "oneshot_press_mpa": s1["cells"][key]["press_state"]["press_setpoint_mpa"],
                "restart_press_mpa": s5["cells"][key]["press_state"]["press_setpoint_mpa"],
                "restart_digest": s5["cells"][key]["checkpoint_digest"],
                "whole_digest": ref.digest,
                "max_tier_delta": max(
                    abs(s5["cells"][key]["tiers"][t]["axial_delta_c"] - ref.delta_by_tier[t])
                    for t in ref.delta_by_tier
                ),
            }
            for key, ref in refs.items()
        }

        all_passed = all(checks.values()) and one_shot_ok and poll_ok and conc_ok and restart_ok and restart_whole_ok
        return MixedAlignmentReport(
            all_passed=all_passed,
            cell_count=len(refs),
            sample_count=len(dataset.good_samples),
            pollution_count=len(dataset.pollution_records),
            cells=cells_view,
            one_shot_max_delta=one_shot_delta,
            one_shot_passed=one_shot_ok,
            mask_invariance_max_delta=poll_delta,
            mask_invariance_passed=poll_ok,
            concurrent_max_delta=conc_delta,
            concurrent_passed=conc_ok,
            restart_max_delta=restart_delta,
            restart_passed=restart_ok,
            restart_vs_whole_max_delta=restart_vs_whole,
            restart_vs_whole_passed=restart_whole_ok,
            idempotent_resume_ok=resume_ok and digest_unchanged,
            packing_decisions=packing_decisions,
            packing_benchmark=packing_benchmark,
            legacy_baseline=legacy_baseline,
            checks=checks,
        )
    finally:
        if own_dir and db_dir is None:
            import shutil

            shutil.rmtree(work_dir, ignore_errors=True)
