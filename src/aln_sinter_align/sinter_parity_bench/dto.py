"""Data transfer objects for parity auditing, fault replay, and memory benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class ParityAuditReport:
    """Comparison metrics across single, micro, full, shuffled, sharded, and padded modes."""

    sample_count: int
    active_count: int
    masked_count: int
    future_quarantined: int
    modes_checked: tuple[str, ...]
    max_temp_delta: float
    max_var_delta: float
    max_press_delta: float
    max_weight_delta: float
    tolerance: float
    passed: bool

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["modes_checked"] = list(self.modes_checked)
        return d


@dataclass(frozen=True, slots=True)
class FaultReplayReport:
    """Verification report covering parity, idempotency, locking, retraction, and rollback."""

    parity: ParityAuditReport
    idempotent_replay_ok: bool
    conflict_guard_ok: bool
    optimistic_lock_ok: bool
    retraction_max_delta: float
    retraction_ok: bool
    rollback_isolation_ok: bool
    all_passed: bool

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["parity"] = self.parity.to_dict()
        return d


@dataclass(frozen=True, slots=True)
class BenchMetricsReport:
    """Throughput, latency, and tracemalloc linear memory scaling benchmark output."""

    items: int
    batches: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_latency_ms: float
    peak_mem_kib: float
    double_scale_peak_mem_kib: float
    memory_growth_ratio: float
    linear_memory_ok: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "items": self.items,
            "batches": self.batches,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_batch_latency_ms": round(self.p95_batch_latency_ms, 4),
            "peak_mem_kib": round(self.peak_mem_kib, 2),
            "double_scale_peak_mem_kib": round(self.double_scale_peak_mem_kib, 2),
            "memory_growth_ratio": round(self.memory_growth_ratio, 3),
            "linear_memory_ok": self.linear_memory_ok,
        }
