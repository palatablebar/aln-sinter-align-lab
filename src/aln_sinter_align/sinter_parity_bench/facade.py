"""Parity verification engine, fault replay runner, and tracemalloc benchmark facade."""

from __future__ import annotations

import random
import time
import tracemalloc
from typing import Sequence

from aln_sinter_align.furnace_ver_wal.dto import (
    CommitConflictError,
    OptimisticLockError,
    SinterCurveVersion,
)
from aln_sinter_align.furnace_ver_wal.facade import FurnaceVersionWal
from aln_sinter_align.grain_drift_fence.facade import GrainDriftMonitor
from aln_sinter_align.press_curve_step.facade import PressCurveController
from aln_sinter_align.ram_stack_ingest.dto import AxialProbeSample, ProbeStatus
from aln_sinter_align.ram_stack_ingest.facade import RamStackIngestor
from aln_sinter_align.sinter_parity_bench.dto import (
    BenchMetricsReport,
    FaultReplayReport,
    ParityAuditReport,
)
from aln_sinter_align.sinter_tier_fold.dto import StackFoldSummary
from aln_sinter_align.sinter_tier_fold.facade import AxialFoldEngine


def generate_synthetic_sinter_samples(
    num_items: int = 180,
    num_tiers: int = 6,
    num_shards: int = 4,
    base_temp_c: float = 1850.0,
    watermark_ms: int = 1_700_000_100_000,
    pad_ratio: float = 0.15,
    future_ratio: float = 0.05,
    outlier_tier: str | None = None,
    seed: int = 9915,
) -> list[AxialProbeSample]:
    """Generate deterministic synthetic AlN hot-press furnace axial probe samples."""
    rng = random.Random(seed)
    samples: list[AxialProbeSample] = []
    for idx in range(num_items):
        tier_idx = (idx % num_tiers) + 1
        tier_id = f"T{tier_idx:02d}"
        is_future = rng.random() < future_ratio
        ts_ms = watermark_ms + rng.randint(500, 15_000) if is_future else watermark_ms - rng.randint(0, 25_000)
        is_pad = (not is_future) and (rng.random() < pad_ratio)
        spike = 18.0 if (outlier_tier == tier_id and not is_pad) else 0.0
        temp_c = 9999.0 if is_pad else (base_temp_c + (tier_idx - (num_tiers + 1) / 2.0) * 0.45 + rng.uniform(-0.35, 0.35) + spike)
        samples.append(
            AxialProbeSample(
                f"SMPL-{idx:05d}", "HPF-09", f"S{idx % num_shards}", tier_id, ts_ms, temp_c, base_temp_c,
                30.0 + rng.uniform(-1.2, 1.2), min(0.999, max(0.82, 0.965 + rng.uniform(-0.02, 0.02))),
                is_pad, ProbeStatus.PAD.value if is_pad else ProbeStatus.OK.value,
            )
        )
    return samples


class SinterParityBench:
    """Runs multi-mode numerical parity checks, fault replays, and O(N) benchmarks."""

    def __init__(self, tolerance: float = 1e-12) -> None:
        self._tolerance = tolerance
        self._ingestor = RamStackIngestor()

    def _run_sequence_mode(
        self,
        batches: Sequence[Sequence[AxialProbeSample]],
        watermark_ms: int,
        version: SinterCurveVersion,
    ) -> tuple[StackFoldSummary, float, dict[str, float]]:
        fold = AxialFoldEngine()
        press = PressCurveController(version)
        drift = GrainDriftMonitor(version)
        for b_idx, batch in enumerate(batches):
            ing = self._ingestor.ingest(batch, watermark_ms=watermark_ms)
            delta = fold.fold_records_to_delta(ing.active_records + ing.masked_records, f"B{b_idx}", version.version_id)
            fold.apply_delta(delta)
            press.accumulate_delta(delta, version)
        summary = fold.summarize()
        return summary, press.apply_accumulated_step(version).press_setpoint_mpa, drift.evaluate_stack(summary, version).tier_weights

    def verify_five_mode_parity(
        self,
        samples: Sequence[AxialProbeSample],
        watermark_ms: int,
        version: SinterCurveVersion | None = None,
        micro_batch_size: int = 7,
        seed: int = 42,
    ) -> ParityAuditReport:
        """Verify exact equivalence across single, micro, full, shuffled, sharded, and padded modes."""
        ver = version or SinterCurveVersion(version_id="v1-parity", curve_name="Parity-1850")
        base_ing = self._ingestor.ingest(samples, watermark_ms=watermark_ms)
        full_sum, full_press, full_w = self._run_sequence_mode([samples], watermark_ms, ver)

        shuffled = list(samples)
        random.Random(seed).shuffle(shuffled)
        padded = list(samples) + [
            AxialProbeSample(
                f"EXTRA-PAD-{i:04d}", "HPF-09", "SPAD", f"T{(i % 6) + 1:02d}", watermark_ms - 1000,
                9999.0, 1850.0, 0.0, 0.0, True, ProbeStatus.PAD.value,
            )
            for i in range(max(6, len(samples) // 4))
        ]
        mode_batches = [
            [[s] for s in samples],
            self._ingestor.slice_micro_batches(samples, micro_batch_size),
            self._ingestor.slice_micro_batches(shuffled, max(2, micro_batch_size - 2)),
            list(self._ingestor.partition_by_shard(samples).values()),
            [padded],
        ]
        max_temp = max_var = max_press = max_w = 0.0
        for batches in mode_batches:
            c_sum, c_press, c_w = self._run_sequence_mode(batches, watermark_ms, ver)
            max_press = max(max_press, abs(full_press - c_press))
            for tid, ref_t in full_sum.tier_results.items():
                ct = c_sum.tier_results[tid]
                max_temp = max(max_temp, abs(ref_t.mean_temp_c - ct.mean_temp_c))
                max_var = max(max_var, abs(ref_t.temp_variance_c2 - ct.temp_variance_c2))
                max_w = max(max_w, abs(full_w.get(tid, 0.0) - c_w.get(tid, 0.0)))

        passed = max(max_temp, max_var, max_press, max_w) <= self._tolerance
        return ParityAuditReport(
            len(samples), base_ing.active_count, base_ing.masked_count, base_ing.future_count,
            ("single", "micro", "full", "shuffled", "sharded", "padded"),
            max_temp, max_var, max_press, max_w, self._tolerance, passed,
        )

    def run_fault_replay(self, seed: int = 9915) -> FaultReplayReport:
        """Exercise parity, WAL idempotency, locking, shard retraction, and rollback isolation."""
        wm = 1_700_000_100_000
        samples = generate_synthetic_sinter_samples(num_items=120, watermark_ms=wm, seed=seed)
        parity = self.verify_five_mode_parity(samples, watermark_ms=wm)
        wal = FurnaceVersionWal(":memory:")
        try:
            v1 = wal.get_active_version()
            shards = self._ingestor.partition_by_shard(samples)
            fold, ref_fold = AxialFoldEngine(), AxialFoldEngine()
            press, drift = PressCurveController(v1), GrainDriftMonitor(v1)
            shard_names = sorted(shards.keys())
            retract_target = shard_names[-1]
            idempotent_ok = conflict_ok = opt_lock_ok = False

            for sname in shard_names:
                ing = self._ingestor.ingest(shards[sname], watermark_ms=wm)
                delta = fold.fold_records_to_delta(ing.active_records + ing.masked_records, sname, v1.version_id)
                summary = fold.apply_delta(delta)
                if sname != retract_target:
                    ref_fold.apply_delta(delta)
                press.accumulate_delta(delta, v1)
                step_r = press.apply_accumulated_step(v1)
                ck = f"commit-{sname}"
                args = (ck, v1.version_id, sname, wm, ing.batch_digest, delta, fold.snapshot_accumulators(), summary.tier_results, step_r.step_index, step_r.press_setpoint_mpa)
                wal.commit_shard_idempotent(*args)
                if sname == shard_names[0]:
                    idempotent_ok = wal.commit_shard_idempotent(*args).idempotent_replay
                    try:
                        wal.commit_shard_idempotent(ck, v1.version_id, sname, wm, "tampered-digest", *args[5:])
                    except CommitConflictError:
                        conflict_ok = True

            ret_res = wal.retract_commit(f"commit-{retract_target}")
            assert ret_res.retracted_delta is not None
            post_ret = fold.retract_delta(ret_res.retracted_delta)
            ref_sum = ref_fold.summarize()
            ret_delta = max(
                max(abs(rt.mean_temp_c - post_ret.tier_results[tid].mean_temp_c), abs(rt.temp_variance_c2 - post_ret.tier_results[tid].temp_variance_c2))
                for tid, rt in ref_sum.tier_results.items()
            )
            retraction_ok = ret_delta <= self._tolerance

            active_now = wal.get_active_version()
            try:
                wal.rollback_to_version(v1.version_id, expected_lock_rev=active_now.lock_rev + 99)
            except OptimisticLockError:
                opt_lock_ok = True

            v2 = wal.register_version(
                SinterCurveVersion("v2-high-dens", "AlN-HighDens-1880C", target_soak_c=1880.0, base_press_mpa=35.0, parent_version_id=v1.version_id),
                activate=True, expected_lock_rev=active_now.lock_rev,
            )
            v2_delta = fold.fold_records_to_delta(self._ingestor.ingest(shards[shard_names[0]], watermark_ms=wm).active_records, shard_names[0], v2.version_id)
            press.accumulate_delta(v2_delta, v2)
            drift.evaluate_stack(post_ret, v2)
            ep_before = drift.epoch_id
            rb = wal.rollback_to_version(v1.version_id, expected_lock_rev=v2.lock_rev)
            discarded = press.sync_version(rb.active_version)
            drift.sync_version(rb.active_version)
            rollback_iso_ok = rb.active_version.version_id == v1.version_id and discarded and press.state().pending_active_count == 0 and drift.epoch_id > ep_before
        finally:
            wal.close()
        all_ok = all((parity.passed, idempotent_ok, conflict_ok, opt_lock_ok, retraction_ok, rollback_iso_ok))
        return FaultReplayReport(parity, idempotent_ok, conflict_ok, opt_lock_ok, ret_delta, retraction_ok, rollback_iso_ok, all_ok)

    def _measure_streaming_peak(self, num_items: int, num_batches: int) -> tuple[float, float, float]:
        wm = 1_700_000_200_000
        ver = SinterCurveVersion(version_id="v1-bench", curve_name="Bench-1850")
        batch_size = max(1, num_items // max(1, num_batches))
        fold, press = AxialFoldEngine(), PressCurveController(ver)
        latencies_ms: list[float] = []
        tracemalloc.start()
        t_start = time.perf_counter()
        remaining, batch_idx = num_items, 0
        while remaining > 0:
            cur_n = min(batch_size, remaining)
            chunk = generate_synthetic_sinter_samples(num_items=cur_n, watermark_ms=wm, seed=9915 + batch_idx)
            b0 = time.perf_counter()
            ing = self._ingestor.ingest(chunk, watermark_ms=wm)
            delta = fold.fold_records_to_delta(ing.active_records + ing.masked_records, f"B{batch_idx}", ver.version_id)
            fold.apply_delta(delta)
            press.accumulate_delta(delta, ver)
            latencies_ms.append((time.perf_counter() - b0) * 1000.0)
            remaining -= cur_n
            batch_idx += 1
        press.apply_accumulated_step(ver)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        latencies_ms.sort()
        return elapsed_ms, latencies_ms[min(len(latencies_ms) - 1, int(0.95 * len(latencies_ms)))], peak_bytes / 1024.0

    def run_benchmark(self, items: int = 600, batches: int = 12) -> BenchMetricsReport:
        """Benchmark throughput, P95 batch latency, and O(N) bounded peak memory scaling."""
        n_items, n_batches = max(20, int(items)), max(2, int(batches))
        elapsed_ms, p95_ms, peak_kib = self._measure_streaming_peak(n_items, n_batches)
        _, _, peak_2x_kib = self._measure_streaming_peak(n_items * 2, n_batches * 2)
        ratio = peak_2x_kib / max(peak_kib, 1.0)
        return BenchMetricsReport(
            n_items, n_batches, elapsed_ms, n_items / max(elapsed_ms / 1000.0, 1e-6),
            p95_ms, peak_kib, peak_2x_kib, ratio, ratio <= 2.6,
        )
