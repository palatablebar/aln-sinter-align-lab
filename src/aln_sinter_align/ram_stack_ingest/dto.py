"""Data transfer objects and contracts for graphite ram stack probe ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class ProbeStatus(str, Enum):
    """Thermocouple and optical probe telemetry status codes."""

    OK = "OK"
    PAD = "PAD"
    OPEN_TC = "OPEN_TC"
    FAULT = "FAULT"


class IngestValidationError(ValueError):
    """Raised when an incoming probe payload violates schema requirements."""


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
        )


@dataclass(frozen=True, slots=True)
class IngestPolicy:
    """Configuration controlling masking, sentinel filtering, and causal horizon."""

    max_lateness_ms: int = 30_000
    min_valid_temp_c: float = -273.15
    max_valid_temp_c: float = 1e13
    sentinel_temps: tuple[float, ...] = (-999.0, 9999.0, -9999.0)
    segment_isolation_mode: str = "single_furnace"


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

    @property
    def active_count(self) -> int:
        return len(self.active_records)

    @property
    def masked_count(self) -> int:
        return len(self.masked_records)

    @property
    def future_count(self) -> int:
        return len(self.future_quarantined)
