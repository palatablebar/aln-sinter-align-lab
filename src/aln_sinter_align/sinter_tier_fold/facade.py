"""Canonical pairwise compensated folding, associative shard merge, and retraction."""

from __future__ import annotations

import hashlib
import math
from dataclasses import replace
from typing import Mapping, Sequence

from aln_sinter_align.axial_delta_norm.facade import (
    dd_add,
    dd_mul,
    dd_reanchor_moments,
    dd_sub,
    dd_to_float,
    pairwise_dd_sum,
)
from aln_sinter_align.ram_stack_ingest.dto import CellCoordinate, MaskedSampleRecord
from aln_sinter_align.sinter_tier_fold.dto import (
    CellBundleDelta,
    FoldInvariantError,
    ShardFoldDelta,
    StackFoldSummary,
    TierAggregateResult,
    TierFoldAccumulator,
)

_VAR_ZERO_FLOOR = 1e-18


def merge_tier_accumulators(left: TierFoldAccumulator, right: TierFoldAccumulator) -> TierFoldAccumulator:
    """Associatively and commutatively combine two accumulators for the same tier."""
    if left.tier_id != right.tier_id:
        raise FoldInvariantError(f"tier mismatch: {left.tier_id} vs {right.tier_id}")
    masked = left.masked_count + right.masked_count
    if left.active_count == 0 and right.active_count == 0:
        return TierFoldAccumulator(tier_id=left.tier_id, active_count=0, masked_count=masked)
    if left.active_count == 0:
        return replace(right, masked_count=masked)
    if right.active_count == 0:
        return replace(left, masked_count=masked)

    anchor = min(left.anchor_temp_c, right.anchor_temp_c)
    l_s1, l_s2 = dd_reanchor_moments(left.active_count, left.anchor_temp_c, left.sum_dt, left.sum_dt2, anchor)
    r_s1, r_s2 = dd_reanchor_moments(right.active_count, right.anchor_temp_c, right.sum_dt, right.sum_dt2, anchor)
    return TierFoldAccumulator(
        tier_id=left.tier_id,
        active_count=left.active_count + right.active_count,
        masked_count=masked,
        anchor_temp_c=anchor,
        sum_dt=dd_add(l_s1, r_s1),
        sum_dt2=dd_add(l_s2, r_s2),
        sum_ref=dd_add(left.sum_ref, right.sum_ref),
        sum_ram=dd_add(left.sum_ram, right.sum_ram),
        sum_density=dd_add(left.sum_density, right.sum_density),
    )


def retract_tier_accumulator(current: TierFoldAccumulator, delta: TierFoldAccumulator) -> TierFoldAccumulator:
    """Reversibly subtract a previously merged shard delta from current tier state."""
    if current.tier_id != delta.tier_id:
        raise FoldInvariantError(f"tier mismatch on retract: {current.tier_id} vs {delta.tier_id}")
    if delta.active_count > current.active_count:
        raise FoldInvariantError(f"cannot retract {delta.active_count} active items from {current.active_count}")
    new_active = current.active_count - delta.active_count
    new_masked = max(0, current.masked_count - delta.masked_count)
    if new_active == 0:
        return TierFoldAccumulator(tier_id=current.tier_id, active_count=0, masked_count=new_masked)
    if delta.active_count == 0:
        return replace(current, masked_count=new_masked)

    anchor = min(current.anchor_temp_c, delta.anchor_temp_c)
    c_s1, c_s2 = dd_reanchor_moments(current.active_count, current.anchor_temp_c, current.sum_dt, current.sum_dt2, anchor)
    d_s1, d_s2 = dd_reanchor_moments(delta.active_count, delta.anchor_temp_c, delta.sum_dt, delta.sum_dt2, anchor)
    return TierFoldAccumulator(
        tier_id=current.tier_id,
        active_count=new_active,
        masked_count=new_masked,
        anchor_temp_c=anchor,
        sum_dt=dd_sub(c_s1, d_s1),
        sum_dt2=dd_sub(c_s2, d_s2),
        sum_ref=dd_sub(current.sum_ref, delta.sum_ref),
        sum_ram=dd_sub(current.sum_ram, delta.sum_ram),
        sum_density=dd_sub(current.sum_density, delta.sum_density),
    )


def finalize_tier_accumulator(acc: TierFoldAccumulator) -> TierAggregateResult:
    """Convert an internal compensated accumulator into batch-invariant tier metrics."""
    if acc.active_count <= 0:
        return TierAggregateResult(acc.tier_id, 0, acc.masked_count, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True)
    n = float(acc.active_count)
    mean_temp = dd_to_float(dd_add((acc.anchor_temp_c, 0.0), (dd_to_float(acc.sum_dt) / n, 0.0)))
    m2 = dd_to_float(dd_sub(acc.sum_dt2, dd_mul(dd_mul(acc.sum_dt, acc.sum_dt), (1.0 / n, 0.0))))
    raw_var = m2 / n
    variance = 0.0 if (raw_var <= _VAR_ZERO_FLOOR or not math.isfinite(raw_var)) else raw_var
    mean_ref = dd_to_float(acc.sum_ref) / n
    return TierAggregateResult(
        tier_id=acc.tier_id,
        active_count=acc.active_count,
        masked_count=acc.masked_count,
        mean_temp_c=mean_temp,
        temp_variance_c2=variance,
        temp_std_c=math.sqrt(variance) if variance > 0.0 else 0.0,
        axial_delta_c=mean_temp - mean_ref,
        mean_ram_mpa=dd_to_float(acc.sum_ram) / n,
        mean_density=dd_to_float(acc.sum_density) / n,
        is_empty=False,
    )


def finalize_stack_summary(accumulators: Mapping[str, TierFoldAccumulator]) -> StackFoldSummary:
    """Produce a deterministic stack-wide summary and canonical digest across tiers."""
    results: dict[str, TierAggregateResult] = {}
    total_active = 0
    total_masked = 0
    active_means: list[float] = []
    weighted_pairs: list[tuple[float, float]] = []
    hasher = hashlib.sha256()

    for tid in sorted(accumulators.keys()):
        res = finalize_tier_accumulator(accumulators[tid])
        results[tid] = res
        total_active += res.active_count
        total_masked += res.masked_count
        if not res.is_empty:
            active_means.append(res.mean_temp_c)
            weighted_pairs.append(dd_mul((res.mean_temp_c, 0.0), (float(res.active_count), 0.0)))
            hasher.update(
                f"{tid}:{res.active_count}:{res.mean_temp_c:.11f}:{res.temp_variance_c2:.11f}:"
                f"{res.mean_ram_mpa:.11f}:{res.mean_density:.11f}|".encode("utf-8")
            )

    span = (max(active_means) - min(active_means)) if active_means else 0.0
    stack_mean = dd_to_float(pairwise_dd_sum(weighted_pairs)) / float(total_active) if total_active > 0 else 0.0
    return StackFoldSummary(results, total_active, total_masked, span, stack_mean, hasher.hexdigest()[:24])


class AxialFoldEngine:
    """Stateful bounded-memory folding engine supporting micro-batch, shard merge, and retraction."""

    def __init__(self) -> None:
        self._tiers: dict[str, TierFoldAccumulator] = {}

    def snapshot_accumulators(self) -> dict[str, TierFoldAccumulator]:
        return dict(sorted(self._tiers.items()))

    def load_accumulators(self, tiers: Mapping[str, TierFoldAccumulator]) -> None:
        self._tiers = dict(tiers)

    def reset(self) -> None:
        self._tiers.clear()

    def fold_records_to_delta(
        self,
        records: Sequence[MaskedSampleRecord],
        shard_id: str,
        version_id: str,
        segment_tag: str = "default",
        cell: CellCoordinate | None = None,
    ) -> ShardFoldDelta:
        """Fold canonicalized records into a reversible per-tier shard delta.

        When ``cell`` is provided the delta is tagged with the
        ``(furnace_id, segment_id)`` isolation coordinate; its tier accumulators
        remain keyed by raw tier id inside that cell.
        """
        grouped_active: dict[str, list[MaskedSampleRecord]] = {}
        masked_by_tier: dict[str, int] = {}
        tiers_seen: set[str] = set()
        total_active = 0
        total_masked = 0

        for rec in records:
            tid = rec.sample.tier_id
            tiers_seen.add(tid)
            if rec.active_mask == 1:
                grouped_active.setdefault(tid, []).append(rec)
                total_active += 1
            else:
                masked_by_tier[tid] = masked_by_tier.get(tid, 0) + 1
                total_masked += 1

        tier_deltas: dict[str, TierFoldAccumulator] = {}
        for tid in sorted(tiers_seen):
            active = sorted(grouped_active.get(tid, []), key=lambda r: r.canonical_key)
            m_count = masked_by_tier.get(tid, 0)
            if not active:
                tier_deltas[tid] = TierFoldAccumulator(tier_id=tid, active_count=0, masked_count=m_count)
                continue
            anchor = min(r.sample.temp_c for r in active)
            dt_pairs = [dd_sub((r.sample.temp_c, 0.0), (anchor, 0.0)) for r in active]
            tier_deltas[tid] = TierFoldAccumulator(
                tier_id=tid,
                active_count=len(active),
                masked_count=m_count,
                anchor_temp_c=anchor,
                sum_dt=pairwise_dd_sum(dt_pairs),
                sum_dt2=pairwise_dd_sum([dd_mul(p, p) for p in dt_pairs]),
                sum_ref=pairwise_dd_sum([(r.sample.ref_temp_c, 0.0) for r in active]),
                sum_ram=pairwise_dd_sum([(r.sample.ram_mpa, 0.0) for r in active]),
                sum_density=pairwise_dd_sum([(r.sample.density_ratio, 0.0) for r in active]),
            )
        if cell is None:
            return ShardFoldDelta(shard_id, version_id, total_active, total_masked, tier_deltas, segment_tag)
        return ShardFoldDelta(
            shard_id=shard_id,
            version_id=version_id,
            active_count=total_active,
            masked_count=total_masked,
            tier_deltas=tier_deltas,
            segment_tag=segment_tag if segment_tag != "default" else cell.segment_id,
            furnace_id=cell.furnace_id,
            segment_id=cell.segment_id,
            cell_key=cell.key,
        )

    def apply_delta(self, delta: ShardFoldDelta) -> StackFoldSummary:
        """Merge a shard delta into the engine state and return the updated summary."""
        for tid, tier_delta in delta.tier_deltas.items():
            existing = self._tiers.get(tid)
            self._tiers[tid] = tier_delta if existing is None else merge_tier_accumulators(existing, tier_delta)
        return finalize_stack_summary(self._tiers)

    def retract_delta(self, delta: ShardFoldDelta) -> StackFoldSummary:
        """Subtract a previously applied shard delta from the engine state."""
        for tid, tier_delta in delta.tier_deltas.items():
            existing = self._tiers.get(tid)
            if existing is None:
                if tier_delta.active_count > 0:
                    raise FoldInvariantError(f"cannot retract unknown tier {tid}")
                continue
            self._tiers[tid] = retract_tier_accumulator(existing, tier_delta)
        return finalize_stack_summary(self._tiers)

    def summarize(self) -> StackFoldSummary:
        return finalize_stack_summary(self._tiers)


class CellFoldRegistry:
    """Stateful registry of one bounded :class:`AxialFoldEngine` per isolation cell.

    The registry keeps the v1 single-stack arithmetic untouched while scoping
    cumulative state by ``(furnace_id, segment_id)``. Each cell retains only
    O(tiers) fixed-size compensated accumulators, so memory stays linear in
    the number of cells and tiers rather than in the number of samples.
    """

    def __init__(self) -> None:
        self._engines: dict[str, AxialFoldEngine] = {}
        self._coords: dict[str, CellCoordinate] = {}

    def cell_keys(self) -> list[str]:
        return sorted(self._engines.keys())

    def coordinates(self) -> dict[str, CellCoordinate]:
        return dict(sorted(self._coords.items()))

    def coordinate(self, cell_key: str) -> CellCoordinate:
        if cell_key not in self._coords:
            raise FoldInvariantError(f"unknown cell key: {cell_key!r}")
        return self._coords[cell_key]

    def get_engine(self, cell_key: str, coordinate: CellCoordinate | None = None) -> AxialFoldEngine:
        engine = self._engines.get(cell_key)
        if engine is None:
            engine = AxialFoldEngine()
            self._engines[cell_key] = engine
            if coordinate is not None:
                self._coords[cell_key] = coordinate
            elif cell_key not in self._coords:
                self._coords[cell_key] = CellCoordinate.parse(cell_key)
        elif coordinate is not None:
            self._coords[cell_key] = coordinate
        return engine

    def fold_delta(
        self,
        coordinate: CellCoordinate,
        records: Sequence[MaskedSampleRecord],
        shard_id: str,
        version_id: str,
    ) -> ShardFoldDelta:
        """Build a tagged single-cell delta from canonicalized records."""
        return AxialFoldEngine().fold_records_to_delta(
            records, shard_id, version_id, cell=coordinate
        )

    def apply_delta(self, delta: ShardFoldDelta) -> StackFoldSummary:
        """Merge a cell-tagged delta into its owning cell engine."""
        if not delta.cell_key:
            raise FoldInvariantError("cannot apply delta without cell_key to CellFoldRegistry")
        coord = CellCoordinate(delta.furnace_id or CellCoordinate.parse(delta.cell_key).furnace_id,
                                delta.segment_id or CellCoordinate.parse(delta.cell_key).segment_id)
        engine = self.get_engine(delta.cell_key, coord)
        return engine.apply_delta(delta)

    def retract_delta(self, delta: ShardFoldDelta) -> StackFoldSummary:
        """Subtract a previously applied cell-tagged delta."""
        if not delta.cell_key:
            raise FoldInvariantError("cannot retract delta without cell_key from CellFoldRegistry")
        engine = self._engines.get(delta.cell_key)
        if engine is None:
            if delta.active_count > 0:
                raise FoldInvariantError(f"cannot retract unknown cell {delta.cell_key!r}")
            return finalize_stack_summary({})
        return engine.retract_delta(delta)

    def summarize_cell(self, cell_key: str) -> StackFoldSummary:
        engine = self._engines.get(cell_key)
        if engine is None:
            return finalize_stack_summary({})
        return engine.summarize()

    def summarize_all(self) -> dict[str, StackFoldSummary]:
        return {key: engine.summarize() for key, engine in sorted(self._engines.items())}

    def snapshot(self) -> dict[str, dict[str, TierFoldAccumulator]]:
        return {key: engine.snapshot_accumulators() for key, engine in sorted(self._engines.items())}

    def load_snapshot(
        self,
        snapshot: Mapping[str, Mapping[str, TierFoldAccumulator]],
        coordinates: Mapping[str, CellCoordinate] | None = None,
    ) -> None:
        """Restore per-cell accumulators (e.g. from WAL checkpoints after restart)."""
        self._engines.clear()
        self._coords.clear()
        for cell_key, tiers in sorted(snapshot.items()):
            engine = AxialFoldEngine()
            engine.load_accumulators(dict(tiers))
            self._engines[cell_key] = engine
            coord = None
            if coordinates is not None and cell_key in coordinates:
                coord = coordinates[cell_key]
            self._coords[cell_key] = coord or CellCoordinate.parse(cell_key)

    def reset(self) -> None:
        self._engines.clear()
        self._coords.clear()

    def total_active_count(self) -> int:
        return sum(engine.summarize().total_active_count for engine in self._engines.values())

    def total_masked_count(self) -> int:
        return sum(engine.summarize().total_masked_count for engine in self._engines.values())

    def build_bundle(
        self,
        version_id: str,
        deltas: Sequence[ShardFoldDelta],
    ) -> CellBundleDelta:
        cells: dict[str, ShardFoldDelta] = {}
        for delta in deltas:
            key = delta.cell_key or f"{delta.furnace_id}\x1f{delta.segment_id}"
            if key in cells:
                raise FoldInvariantError(f"duplicate cell delta in bundle: {key!r}")
            cells[key] = delta
        return CellBundleDelta(version_id=version_id, cells=cells)

    def apply_bundle(self, bundle: CellBundleDelta) -> dict[str, StackFoldSummary]:
        return {key: self.apply_delta(delta) for key, delta in sorted(bundle.cells.items())}

    def retract_bundle(self, bundle: CellBundleDelta) -> dict[str, StackFoldSummary]:
        return {key: self.retract_delta(delta) for key, delta in sorted(bundle.cells.items())}
