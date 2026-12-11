"""Facade service for causal watermark gating, spacer masking, and canonical sort."""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, Sequence

from aln_sinter_align.ram_stack_ingest.dto import (
    AxialProbeSample,
    IngestBatchResult,
    IngestPolicy,
    IngestValidationError,
    MaskedSampleRecord,
    ProbeStatus,
)


def canonical_sample_key(sample: AxialProbeSample) -> tuple[str, int, str, str]:
    """Return total-order canonical key independent of arrival or shard order."""
    return (sample.tier_id, sample.event_ts_ms, sample.sample_id, sample.shard_id)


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
                f"{s.tier_id}:{s.event_ts_ms}:{s.sample_id}:{s.shard_id}:"
                f"{s.temp_c:.12g}:{s.ram_mpa:.12g}:{s.density_ratio:.12g};"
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

        for sample in materialized:
            if sample.event_ts_ms > effective_wm:
                future_list.append(sample)
                continue
            active_mask, reason = self._classify_mask(sample)
            is_late = sample.event_ts_ms < late_cutoff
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

    def slice_micro_batches(
        self,
        samples: Sequence[AxialProbeSample],
        batch_size: int,
    ) -> list[list[AxialProbeSample]]:
        """Split a sample sequence into fixed-size micro-batches."""
        if batch_size <= 0:
            raise IngestValidationError("batch_size must be positive")
        return [list(samples[i : i + batch_size]) for i in range(0, len(samples), batch_size)]
