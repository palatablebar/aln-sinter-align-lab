"""Data contracts for shifted-anchor axial thermal centering and variance guards."""

from __future__ import annotations

from dataclasses import dataclass

from aln_sinter_align.ram_stack_ingest.dto import MaskedSampleRecord

CompensatedPair = tuple[float, float]


@dataclass(frozen=True, slots=True)
class NormalizationConfig:
    """Numerical safety tolerances for high-baseline thermal moment scaling."""

    variance_floor: float = 1e-18
    std_eps: float = 1e-12
    ddof: int = 0
    clip_z_limit: float = 1e6


@dataclass(frozen=True, slots=True)
class TierMomentStats:
    """Shifted-anchor moments for a single axial die tier."""

    tier_id: str
    active_count: int
    masked_count: int
    anchor_temp_c: float
    mean_temp_c: float
    variance_c2: float
    std_c: float
    min_temp_c: float
    max_temp_c: float
    is_empty: bool
    is_zero_variance: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "tier_id": self.tier_id,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "anchor_temp_c": self.anchor_temp_c,
            "mean_temp_c": self.mean_temp_c,
            "variance_c2": self.variance_c2,
            "std_c": self.std_c,
            "min_temp_c": self.min_temp_c,
            "max_temp_c": self.max_temp_c,
            "is_empty": self.is_empty,
            "is_zero_variance": self.is_zero_variance,
        }


@dataclass(frozen=True, slots=True)
class NormalizedProbeRecord:
    """Probe sample enriched with shifted axial deviation and safeguarded z-score."""

    record: MaskedSampleRecord
    tier_mean_temp_c: float
    centered_delta_c: float
    ref_delta_c: float
    z_score: float
    is_zero_variance_tier: bool


@dataclass(frozen=True, slots=True)
class NormalizationBatchResult:
    """Output bundle containing per-tier safe moments and normalized probe records."""

    tier_moments: dict[str, TierMomentStats]
    normalized_records: tuple[NormalizedProbeRecord, ...]
    zero_variance_tiers: tuple[str, ...]
    empty_tiers: tuple[str, ...]
