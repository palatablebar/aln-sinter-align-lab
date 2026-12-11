"""Data transfer objects for reversible multi-tier graphite die folding."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from aln_sinter_align.axial_delta_norm.dto import CompensatedPair


class FoldInvariantError(ValueError):
    """Raised when a fold merge or retraction violates state invariants."""


@dataclass(frozen=True, slots=True)
class TierFoldAccumulator:
    """Fixed-size O(1) compensated folding state for one axial die tier."""

    tier_id: str
    active_count: int = 0
    masked_count: int = 0
    anchor_temp_c: float = 0.0
    sum_dt: CompensatedPair = (0.0, 0.0)
    sum_dt2: CompensatedPair = (0.0, 0.0)
    sum_ref: CompensatedPair = (0.0, 0.0)
    sum_ram: CompensatedPair = (0.0, 0.0)
    sum_density: CompensatedPair = (0.0, 0.0)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("sum_dt", "sum_dt2", "sum_ref", "sum_ram", "sum_density"):
            d[k] = list(d[k])
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TierFoldAccumulator:
        pair = lambda k: (float(raw[k][0]), float(raw[k][1]))
        return cls(
            tier_id=str(raw["tier_id"]),
            active_count=int(raw["active_count"]),
            masked_count=int(raw["masked_count"]),
            anchor_temp_c=float(raw["anchor_temp_c"]),
            sum_dt=pair("sum_dt"),
            sum_dt2=pair("sum_dt2"),
            sum_ref=pair("sum_ref"),
            sum_ram=pair("sum_ram"),
            sum_density=pair("sum_density"),
        )


@dataclass(frozen=True, slots=True)
class ShardFoldDelta:
    """Reversible per-tier fold delta produced by one micro-batch or shard.

    When the delta belongs to one isolated ``(furnace_id, segment_id)`` cell,
    ``cell_key`` carries the canonical ``furnace\\x1fsegment`` coordinate and
    ``tier_deltas`` remains keyed by raw axial tier id inside that cell.
    """

    shard_id: str
    version_id: str
    active_count: int
    masked_count: int
    tier_deltas: dict[str, TierFoldAccumulator]
    segment_tag: str = "default"
    furnace_id: str = ""
    segment_id: str = "default"
    cell_key: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "version_id": self.version_id,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "segment_tag": self.segment_tag,
            "furnace_id": self.furnace_id,
            "segment_id": self.segment_id,
            "cell_key": self.cell_key,
            "tier_deltas": {k: v.to_dict() for k, v in sorted(self.tier_deltas.items())},
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ShardFoldDelta:
        tiers = {str(k): TierFoldAccumulator.from_dict(v) for k, v in dict(raw["tier_deltas"]).items()}
        return cls(
            shard_id=str(raw["shard_id"]),
            version_id=str(raw["version_id"]),
            active_count=int(raw["active_count"]),
            masked_count=int(raw["masked_count"]),
            tier_deltas=tiers,
            segment_tag=str(raw.get("segment_tag", "default")),
            furnace_id=str(raw.get("furnace_id", "")),
            segment_id=str(raw.get("segment_id", "default")),
            cell_key=str(raw.get("cell_key", "")),
        )


@dataclass(frozen=True, slots=True)
class CellBundleDelta:
    """One idempotent commit's worth of cell-scoped shard deltas.

    A mixed micro-batch packing produces one bundle containing one
    :class:`ShardFoldDelta` per touched ``(furnace, segment)`` cell. The bundle
    is the reversible ledger unit used by the multi-furnace WAL path.
    """

    version_id: str
    cells: dict[str, ShardFoldDelta]

    KIND = "cell_bundle_v1"

    @property
    def active_count(self) -> int:
        return sum(d.active_count for d in self.cells.values())

    @property
    def masked_count(self) -> int:
        return sum(d.masked_count for d in self.cells.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.KIND,
            "version_id": self.version_id,
            "cells": {k: v.to_dict() for k, v in sorted(self.cells.items())},
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CellBundleDelta:
        if isinstance(raw, str):
            import json

            raw = json.loads(raw)
        cells_raw = dict(raw.get("cells", {}))
        cells = {str(k): ShardFoldDelta.from_dict(v) for k, v in cells_raw.items()}
        return cls(version_id=str(raw.get("version_id", "")), cells=cells)

    @classmethod
    def parse_maybe_bundle(cls, raw: dict[str, Any] | str) -> "CellBundleDelta | ShardFoldDelta":
        """Decode a stored delta_json that may be either a bundle or legacy delta."""
        import json

        data = json.loads(raw) if isinstance(raw, str) else raw
        if isinstance(data, dict) and data.get("kind") == cls.KIND:
            return cls.from_dict(data)
        return ShardFoldDelta.from_dict(data)


@dataclass(frozen=True, slots=True)
class TierAggregateResult:
    """Finalized batch-invariant axial metrics for a single die tier."""

    tier_id: str
    active_count: int
    masked_count: int
    mean_temp_c: float
    temp_variance_c2: float
    temp_std_c: float
    axial_delta_c: float
    mean_ram_mpa: float
    mean_density: float
    is_empty: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class StackFoldSummary:
    """Stack-wide finalized axial thermal gradient summary across all tiers."""

    tier_results: dict[str, TierAggregateResult]
    total_active_count: int
    total_masked_count: int
    stack_axial_span_c: float
    stack_mean_temp_c: float
    canonical_digest: str
