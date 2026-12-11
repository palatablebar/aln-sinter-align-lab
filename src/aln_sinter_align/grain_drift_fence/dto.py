"""Data contracts for axial grain drift scoring, stable weights, and outlier fencing."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TierDriftAssessment:
    """Per-tier abnormal grain growth and thermal runaway assessment."""

    tier_id: str
    active_count: int
    raw_drift_score: float
    normalized_weight: float
    robust_z_score: float
    is_isolated: bool
    isolation_reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "tier_id": self.tier_id,
            "active_count": self.active_count,
            "raw_drift_score": self.raw_drift_score,
            "normalized_weight": self.normalized_weight,
            "robust_z_score": self.robust_z_score,
            "is_isolated": self.is_isolated,
            "isolation_reason": self.isolation_reason,
        }


@dataclass(frozen=True, slots=True)
class DriftFenceReport:
    """Stack-wide drift fence evaluation under a specific sintering curve version."""

    version_id: str
    epoch_id: int
    assessments: dict[str, TierDriftAssessment]
    tier_weights: dict[str, float]
    isolated_tiers: tuple[str, ...]
    log_partition_index: float
    weight_sum: float

    def to_dict(self) -> dict[str, object]:
        return {
            "version_id": self.version_id,
            "epoch_id": self.epoch_id,
            "tier_weights": self.tier_weights,
            "isolated_tiers": list(self.isolated_tiers),
            "log_partition_index": self.log_partition_index,
            "weight_sum": self.weight_sum,
            "assessments": {k: v.to_dict() for k, v in sorted(self.assessments.items())},
        }
