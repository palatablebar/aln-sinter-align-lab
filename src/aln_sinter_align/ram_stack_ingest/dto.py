"""Data transfer objects and contracts for graphite ram stack probe ingestion."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Any, ClassVar


class ProbeStatus(str, Enum):
    """Thermocouple and optical probe telemetry status codes."""

    OK = "OK"
    PAD = "PAD"
    OPEN_TC = "OPEN_TC"
    FAULT = "FAULT"


class IngestValidationError(ValueError):
    """Raised when an incoming probe payload violates schema requirements."""


@dataclass(frozen=True, slots=True)
class CellCoordinate:
    """Canonical isolation coordinate of one furnace's one sintering segment.

    Same-numbered tiers (``T01`` ...) exist independently inside every
    ``(furnace_id, segment_id)`` cell; all axial aggregation is scoped by this
    coordinate so mixed multi-furnace / multi-segment streams never cross-talk.
    """

    furnace_id: str
    segment_id: str

    SEP: ClassVar[str] = "\x1f"

    @property
    def key(self) -> str:
        """Stable machine key used in fold registries and SQLite rows."""
        return f"{self.furnace_id}{CellCoordinate.SEP}{self.segment_id}"

    @property
    def slug(self) -> str:
        """Filesystem/commit-key-safe readable suffix."""
        safe_f = "".join(ch if ch.isalnum() or ch in ".-_" else "_" for ch in self.furnace_id)
        safe_s = "".join(ch if ch.isalnum() or ch in ".-_" else "_" for ch in self.segment_id)
        return f"{safe_f}__{safe_s}"

    @property
    def digest12(self) -> str:
        return hashlib.sha256(self.key.encode("utf-8")).hexdigest()[:12]

    def commit_suffix(self) -> str:
        """Deterministic, collision-free suffix for derived per-cell commit keys."""
        return f"{self.slug}-{self.digest12}"

    def qualified_tier_key(self, tier_id: str) -> str:
        """Composite ``cell + tier`` key for flat diagnostic maps."""
        return f"{self.key}{CellCoordinate.SEP}{tier_id}"

    @classmethod
    def parse(cls, key: str) -> "CellCoordinate":
        if CellCoordinate.SEP in key:
            furnace_id, segment_id = key.split(CellCoordinate.SEP, 1)
            return cls(furnace_id=furnace_id, segment_id=segment_id)
        return cls(furnace_id="HPF-01", segment_id=key)


@dataclass(frozen=True, slots=True)
class AxialProbeSample:
    """Single axial temperature, pressure, and density sample from one die tier."""

    sample_id: str
    furnace_id: str
    shard_id: str
    tier_id: str
    event_ts_ms: int
    temp_c: float
    ref_temp_c: float
    ram_mpa: float
    density_ratio: float
    is_spacer_pad: bool = False
    probe_status: str = ProbeStatus.OK.value
    sentinel_code: int = 0
    segment_id: str = "default"

    def to_dict(self) -> dict[str, Any]:
        """Serialize sample into a JSON-compatible dictionary."""
        return {
            "sample_id": self.sample_id,
            "furnace_id": self.furnace_id,
            "shard_id": self.shard_id,
            "tier_id": self.tier_id,
            "event_ts_ms": self.event_ts_ms,
            "temp_c": self.temp_c,
            "ref_temp_c": self.ref_temp_c,
            "ram_mpa": self.ram_mpa,
            "density_ratio": self.density_ratio,
            "is_spacer_pad": self.is_spacer_pad,
            "probe_status": self.probe_status,
            "sentinel_code": self.sentinel_code,
            "segment_id": self.segment_id,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> AxialProbeSample:
        """Construct and validate a sample from a raw mapping."""
        required = ("sample_id", "tier_id", "event_ts_ms", "temp_c")
        for key in required:
            if key not in raw:
                raise IngestValidationError(f"missing required sample field: {key}")
        sample_id = str(raw["sample_id"]).strip()
        tier_id = str(raw["tier_id"]).strip()
        if not sample_id or not tier_id:
            raise IngestValidationError("sample_id and tier_id must be non-empty")
        segment_raw = (
            raw.get("segment_id")
            or raw.get("sinter_segment")
            or raw.get("segment")
            or raw.get("stage")
            or raw.get("segment_tag")
            or "default"
        )
        segment_id = str(segment_raw).strip() or "default"
        return cls(
            sample_id=sample_id,
            furnace_id=str(raw.get("furnace_id", "HPF-01")),
            shard_id=str(raw.get("shard_id", "S0")),
            tier_id=tier_id,
            event_ts_ms=int(raw["event_ts_ms"]),
            temp_c=float(raw["temp_c"]),
            ref_temp_c=float(raw.get("ref_temp_c", 1850.0)),
            ram_mpa=float(raw.get("ram_mpa", 30.0)),
            density_ratio=float(raw.get("density_ratio", 0.96)),
            is_spacer_pad=bool(raw.get("is_spacer_pad", False)),
            probe_status=str(raw.get("probe_status", ProbeStatus.OK.value)),
            sentinel_code=int(raw.get("sentinel_code", 0)),
            segment_id=segment_id,
        )


@dataclass(frozen=True, slots=True)
class IngestPolicy:
    """Configuration controlling masking, sentinel filtering, and causal horizon."""

    max_lateness_ms: int = 30_000
    min_valid_temp_c: float = -273.15
    max_valid_temp_c: float = 1e13
    sentinel_temps: tuple[float, ...] = (-999.0, 9999.0, -9999.0)
    # Phase-2 mixed micro-batch isolation mode:
    #   "single_furnace" / "legacy": v1 behavior, tier-only aggregation coordinate
    #   "furnace_segment" / "cell": strict (furnace_id, segment_id, tier_id) cells
    #   "auto": cell isolation whenever a batch/stream spans >1 cell, else legacy
    segment_isolation_mode: str = "single_furnace"
    # When True, samples whose event time is older than watermark-max_lateness_ms
    # (overdue arrivals) are zero-contribution masked as ``late_overdue`` instead
    # of being flagged and counted as active.
    exclude_late: bool = False
    # Adaptive packing guardrails used by AdaptivePackPlanner.
    pack_max_items: int = 512
    pack_max_cells: int = 16
    latency_budget_ms: float = 8.0

    def normalized_isolation_mode(self) -> str:
        """Return one of ``legacy``, ``cell``, or ``auto``."""
        mode = self.segment_isolation_mode.strip().lower().replace("-", "_")
        aliases = {
            "single_furnace": "legacy",
            "legacy": "legacy",
            "none": "legacy",
            "furnace_segment": "cell",
            "furnace_segment_isolation": "cell",
            "multi_cell": "cell",
            "cell": "cell",
            "segment_isolated": "cell",
            "auto": "auto",
            "adaptive": "auto",
        }
        if mode not in aliases:
            raise IngestValidationError(
                f"unsupported segment_isolation_mode: {self.segment_isolation_mode!r}"
            )
        return aliases[mode]


@dataclass(frozen=True, slots=True)
class PackingDecision:
    """Result of the system's adaptive mixed-batch vs per-cell split decision."""

    action: str  # "single_cell" | "mixed_pack" | "split_by_cell"
    cell_count: int
    item_count: int
    cell_item_counts: dict[str, int]
    reason: str
    estimated_commit_batches: int
    split_cell_keys: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "cell_count": self.cell_count,
            "item_count": self.item_count,
            "cell_item_counts": dict(sorted(self.cell_item_counts.items())),
            "reason": self.reason,
            "estimated_commit_batches": self.estimated_commit_batches,
            "split_cell_keys": list(self.split_cell_keys),
        }


@dataclass(frozen=True, slots=True)
class MaskedSampleRecord:
    """Canonicalized sample annotated with binary activity mask and lateness state."""

    sample: AxialProbeSample
    active_mask: int
    weight: float
    mask_reason: str
    is_late: bool
    canonical_key: tuple[str, int, str, str]


@dataclass(frozen=True, slots=True)
class IngestBatchResult:
    """Output of causal watermark filtering, masking, and canonical ordering."""

    watermark_ms: int
    active_records: tuple[MaskedSampleRecord, ...]
    masked_records: tuple[MaskedSampleRecord, ...]
    future_quarantined: tuple[AxialProbeSample, ...]
    late_count: int
    batch_digest: str
    overdue_count: int = 0

    @property
    def active_count(self) -> int:
        return len(self.active_records)

    @property
    def masked_count(self) -> int:
        return len(self.masked_records)

    @property
    def future_count(self) -> int:
        return len(self.future_quarantined)
