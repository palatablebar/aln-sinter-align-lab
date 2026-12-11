"""Facade service for causal watermark gating, spacer masking, and canonical sort."""

from __future__ import annotations

import hashlib
import math
import threading
from collections import deque
from typing import Iterable, Sequence

from aln_sinter_align.ram_stack_ingest.dto import (
    AxialProbeSample,
    CellCoordinate,
    IngestBatchResult,
    IngestPolicy,
    IngestValidationError,
    MaskedSampleRecord,
    PackingDecision,
    ProbeStatus,
)


def canonical_sample_key(sample: AxialProbeSample) -> tuple[str, int, str, str]:
    """Return total-order canonical key independent of arrival or shard order."""
    return (sample.tier_id, sample.event_ts_ms, sample.sample_id, sample.shard_id)


def sample_cell_coordinate(sample: AxialProbeSample) -> CellCoordinate:
    """Return the furnace/segment isolation cell owning a sample."""
    return CellCoordinate(furnace_id=sample.furnace_id, segment_id=sample.segment_id)


def group_samples_by_cell(
    samples: Sequence[AxialProbeSample],
) -> dict[CellCoordinate, list[AxialProbeSample]]:
    """Group samples deterministically by ``(furnace_id, segment_id)`` cell."""
    grouped: dict[CellCoordinate, list[AxialProbeSample]] = {}
    for sample in samples:
        grouped.setdefault(sample_cell_coordinate(sample), []).append(sample)
    return dict(sorted(grouped.items(), key=lambda kv: kv[0].key))


def parse_raw_samples(raw_items: Sequence[dict[str, object]]) -> list[AxialProbeSample]:
    """Parse a sequence of JSON mappings into validated AxialProbeSample objects."""
    if not isinstance(raw_items, Sequence):
        raise IngestValidationError("samples payload must be a list of objects")
    parsed: list[AxialProbeSample] = []
    for idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            raise IngestValidationError(f"sample at index {idx} must be a mapping")
        parsed.append(AxialProbeSample.from_dict(item))
    return parsed


class RamStackIngestor:
    """Filters future-horizon leakage, masks spacer/fault probes, and sorts canonically."""

    def __init__(self, policy: IngestPolicy | None = None) -> None:
        self._policy = policy or IngestPolicy()

    @property
    def policy(self) -> IngestPolicy:
        return self._policy

    def _classify_mask(self, sample: AxialProbeSample) -> tuple[int, str]:
        if sample.is_spacer_pad:
            return 0, "spacer_pad"
        if sample.probe_status != ProbeStatus.OK.value:
            return 0, f"probe_{sample.probe_status.lower()}"
        if sample.sentinel_code != 0:
            return 0, f"sentinel_code_{sample.sentinel_code}"
        vals = (sample.temp_c, sample.ref_temp_c, sample.ram_mpa, sample.density_ratio)
        if not all(math.isfinite(v) for v in vals):
            return 0, "non_finite"
        if sample.temp_c <= self._policy.min_valid_temp_c:
            return 0, "below_absolute_min"
        if sample.temp_c >= self._policy.max_valid_temp_c:
            return 0, "above_sensor_ceiling"
        for sentinel in self._policy.sentinel_temps:
            if abs(sample.temp_c - sentinel) <= 1e-9:
                return 0, "sentinel_temp"
        if sample.density_ratio < 0.0 or sample.density_ratio > 1.5:
            return 0, "density_out_of_bounds"
        return 1, "active"

    def _compute_digest(
        self,
        watermark_ms: int,
        active_records: Sequence[MaskedSampleRecord],
        masked_count: int,
        future_count: int,
    ) -> str:
        hasher = hashlib.sha256()
        hasher.update(f"wm={watermark_ms}|m={masked_count}|f={future_count}|".encode("utf-8"))
        for rec in active_records:
            s = rec.sample
            line = (
                f"{s.furnace_id}|{s.segment_id}|{s.tier_id}:{s.event_ts_ms}:{s.sample_id}:"
                f"{s.shard_id}:{s.temp_c:.12g}:{s.ram_mpa:.12g}:{s.density_ratio:.12g};"
            )
            hasher.update(line.encode("utf-8"))
        return hasher.hexdigest()[:24]

    def ingest(
        self,
        samples: Iterable[AxialProbeSample],
        watermark_ms: int | None = None,
    ) -> IngestBatchResult:
        """Apply causal watermark fence, zero-contribution masking, and canonical sort."""
        materialized = list(samples)
        if watermark_ms is None:
            effective_wm = max((s.event_ts_ms for s in materialized), default=0)
        else:
            effective_wm = int(watermark_ms)

        late_cutoff = effective_wm - self._policy.max_lateness_ms
        active_list: list[MaskedSampleRecord] = []
        masked_list: list[MaskedSampleRecord] = []
        future_list: list[AxialProbeSample] = []
        late_count = 0
        overdue_count = 0

        for sample in materialized:
            if sample.event_ts_ms > effective_wm:
                future_list.append(sample)
                continue
            active_mask, reason = self._classify_mask(sample)
            is_late = sample.event_ts_ms < late_cutoff
            if active_mask == 1 and is_late and self._policy.exclude_late:
                # Overdue arrival beyond the allowed lateness window is never allowed
                # to move the axial delta of the current batch.
                active_mask = 0
                reason = "late_overdue"
                overdue_count += 1
            key = canonical_sample_key(sample)
            rec = MaskedSampleRecord(
                sample=sample,
                active_mask=active_mask,
                weight=1.0 if active_mask == 1 else 0.0,
                mask_reason=reason,
                is_late=is_late,
                canonical_key=key,
            )
            if active_mask == 1:
                if is_late:
                    late_count += 1
                active_list.append(rec)
            else:
                masked_list.append(rec)

        active_list.sort(key=lambda r: r.canonical_key)
        masked_list.sort(key=lambda r: r.canonical_key)
        future_list.sort(key=canonical_sample_key)
        digest = self._compute_digest(
            watermark_ms=effective_wm,
            active_records=active_list,
            masked_count=len(masked_list),
            future_count=len(future_list),
        )
        return IngestBatchResult(
            watermark_ms=effective_wm,
            active_records=tuple(active_list),
            masked_records=tuple(masked_list),
            future_quarantined=tuple(future_list),
            late_count=late_count,
            batch_digest=digest,
            overdue_count=overdue_count,
        )

    def partition_by_shard(
        self,
        samples: Sequence[AxialProbeSample],
    ) -> dict[str, list[AxialProbeSample]]:
        """Group samples deterministically by shard_id for multi-shard fold verification."""
        grouped: dict[str, list[AxialProbeSample]] = {}
        for sample in samples:
            grouped.setdefault(sample.shard_id, []).append(sample)
        return dict(sorted(grouped.items(), key=lambda kv: kv[0]))

    def partition_by_cell(
        self,
        samples: Sequence[AxialProbeSample],
    ) -> dict[CellCoordinate, list[AxialProbeSample]]:
        """Group samples by ``(furnace_id, segment_id)`` isolation cell."""
        return group_samples_by_cell(samples)

    def slice_micro_batches(
        self,
        samples: Sequence[AxialProbeSample],
        batch_size: int,
    ) -> list[list[AxialProbeSample]]:
        """Split a sample sequence into fixed-size micro-batches."""
        if batch_size <= 0:
            raise IngestValidationError("batch_size must be positive")
        return [list(samples[i : i + batch_size]) for i in range(0, len(samples), batch_size)]


class AdaptivePackPlanner:
    """Decides whether an arrival chunk is packed mixed or split per furnace/segment.

    Cell-scoped compensated folding makes mixed packing numerically safe (each
    ``(furnace, segment, tier)`` coordinate is aggregated independently), so the
    fast path is mixed packing. The planner only chooses physical per-cell split
    when a chunk would otherwise exceed the bounded-latency / bounded-memory
    guardrails or when recent observed batch latency breaches the budget.
    """

    def __init__(
        self,
        policy: IngestPolicy | None = None,
        latency_window: int = 32,
        decision_window: int = 256,
    ) -> None:
        self._policy = policy or IngestPolicy()
        self._latency_ms: deque[float] = deque(maxlen=latency_window)
        self._recent_decisions: deque[PackingDecision] = deque(maxlen=decision_window)
        self._decision_counts: dict[str, int] = {
            "single_cell": 0, "mixed_pack": 0, "split_by_cell": 0,
        }
        self._lock = threading.Lock()

    @property
    def policy(self) -> IngestPolicy:
        return self._policy

    @property
    def decisions(self) -> tuple[PackingDecision, ...]:
        with self._lock:
            return tuple(self._recent_decisions)

    def observe_latency_ms(self, latency_ms: float) -> None:
        """Feed an observed end-to-end batch latency for feedback splitting."""
        if math.isfinite(latency_ms) and latency_ms >= 0.0:
            with self._lock:
                self._latency_ms.append(float(latency_ms))

    def recent_p95_latency_ms(self) -> float:
        with self._lock:
            if not self._latency_ms:
                return 0.0
            ordered = sorted(self._latency_ms)
        idx = min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))
        return ordered[idx]

    def plan(
        self,
        samples: Sequence[AxialProbeSample],
        *,
        force_split: bool = False,
        observed_p95_ms: float | None = None,
    ) -> PackingDecision:
        """Return the deterministic packing decision for one incoming chunk."""
        counts: dict[str, int] = {}
        coords: dict[str, CellCoordinate] = {}
        for sample in samples:
            coord = sample_cell_coordinate(sample)
            coords[coord.key] = coord
            counts[coord.key] = counts.get(coord.key, 0) + 1
        cell_keys = sorted(counts)
        n_items = len(samples)
        k_cells = len(cell_keys)
        p95 = self.recent_p95_latency_ms() if observed_p95_ms is None else float(observed_p95_ms)
        budget = self._policy.latency_budget_ms

        if force_split:
            # Explicit caller force always wins. The isolation mode only changes
            # aggregation keying; cell-scoped keys make a mixed pack safe.
            decision = PackingDecision(
                action="split_by_cell",
                cell_count=k_cells,
                item_count=n_items,
                cell_item_counts=counts,
                reason="forced_per_cell_split",
                estimated_commit_batches=max(1, k_cells),
                split_cell_keys=tuple(cell_keys),
            )
        elif k_cells <= 1:
            decision = PackingDecision(
                action="single_cell",
                cell_count=k_cells,
                item_count=n_items,
                cell_item_counts=counts,
                reason="all_samples_share_one_cell",
                estimated_commit_batches=1,
            )
        elif n_items <= self._policy.pack_max_items and k_cells <= self._policy.pack_max_cells:
            over_budget = p95 > budget
            if over_budget:
                decision = PackingDecision(
                    action="split_by_cell",
                    cell_count=k_cells,
                    item_count=n_items,
                    cell_item_counts=counts,
                    reason=f"recent_p95_latency_{p95:.3f}ms_exceeds_budget_{budget:.3f}ms",
                    estimated_commit_batches=k_cells,
                    split_cell_keys=tuple(cell_keys),
                )
            else:
                decision = PackingDecision(
                    action="mixed_pack",
                    cell_count=k_cells,
                    item_count=n_items,
                    cell_item_counts=counts,
                    reason="cell_scoped_fold_isolates_coordinates_with_single_commit",
                    estimated_commit_batches=1,
                )
        else:
            reason_parts = []
            if n_items > self._policy.pack_max_items:
                reason_parts.append(f"items_{n_items}>max_{self._policy.pack_max_items}")
            if k_cells > self._policy.pack_max_cells:
                reason_parts.append(f"cells_{k_cells}>max_{self._policy.pack_max_cells}")
            decision = PackingDecision(
                action="split_by_cell",
                cell_count=k_cells,
                item_count=n_items,
                cell_item_counts=counts,
                reason="bounded_batch_guardrails:" + ",".join(reason_parts),
                estimated_commit_batches=k_cells,
                split_cell_keys=tuple(cell_keys),
            )
        with self._lock:
            self._recent_decisions.append(decision)
            self._decision_counts[decision.action] = self._decision_counts.get(decision.action, 0) + 1
        return decision

    def summarize_decisions(self) -> dict[str, int]:
        with self._lock:
            return dict(self._decision_counts)
