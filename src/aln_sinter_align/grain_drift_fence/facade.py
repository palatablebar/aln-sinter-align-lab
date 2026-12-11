"""Overflow/underflow-safe drift weighting and robust outlier tier isolation."""

from __future__ import annotations

import math
import statistics
from typing import Mapping

from aln_sinter_align.axial_delta_norm.facade import dd_to_float, pairwise_dd_sum
from aln_sinter_align.furnace_ver_wal.dto import SinterCurveVersion
from aln_sinter_align.grain_drift_fence.dto import (
    DriftFenceReport,
    TierDriftAssessment,
)
from aln_sinter_align.sinter_tier_fold.dto import StackFoldSummary

_MIN_SCALE_TEMP = 1e-6
_EXP_FLOOR = -700.0
_MAD_SCALE = 1.4826
_ROBUST_FLOOR_C = 0.75


def compute_stable_tier_weights(
    raw_scores: Mapping[str, float],
    scale_temp: float = 1.5,
) -> tuple[dict[str, float], float]:
    """Compute overflow/underflow-safe normalized weights via max-shifted exponentials."""
    if not raw_scores:
        return {}, 0.0
    scale = max(float(scale_temp), _MIN_SCALE_TEMP)
    ordered_keys = sorted(raw_scores.keys())
    scaled: dict[str, float] = {}
    for k in ordered_keys:
        val = float(raw_scores[k])
        scaled[k] = val / scale if math.isfinite(val) else 0.0

    max_scaled = max(scaled.values())
    exp_terms: dict[str, float] = {}
    for k in ordered_keys:
        shifted = scaled[k] - max_scaled
        exp_terms[k] = math.exp(_EXP_FLOOR) if shifted < _EXP_FLOOR else math.exp(shifted)

    denom = dd_to_float(pairwise_dd_sum([(exp_terms[k], 0.0) for k in ordered_keys]))
    weights = {k: exp_terms[k] / denom for k in ordered_keys}
    log_partition = scale * (max_scaled + math.log(denom))
    return weights, log_partition


class GrainDriftMonitor:
    """Evaluates AlN abnormal grain growth risk and fences outlier tiers per curve version."""

    def __init__(self, initial_version: SinterCurveVersion) -> None:
        self._version = initial_version
        self._epoch_id = 1
        self._last_report: DriftFenceReport | None = None

    @property
    def epoch_id(self) -> int:
        return self._epoch_id

    @property
    def last_report(self) -> DriftFenceReport | None:
        return self._last_report

    def sync_version(self, curve_version: SinterCurveVersion) -> bool:
        """Reset drift fence epoch when active curve version changes."""
        if curve_version.version_id == self._version.version_id:
            self._version = curve_version
            return False
        self._version = curve_version
        self._epoch_id += 1
        self._last_report = None
        return True

    def _compute_robust_z(
        self,
        active_means: Mapping[str, float],
        target_soak_c: float,
    ) -> dict[str, float]:
        if not active_means:
            return {}
        ordered_vals = [active_means[k] for k in sorted(active_means.keys())]
        if len(ordered_vals) < 3:
            return {
                k: abs(v - target_soak_c) / _ROBUST_FLOOR_C
                for k, v in active_means.items()
            }
        med = statistics.median(ordered_vals)
        abs_devs = [abs(v - med) for v in ordered_vals]
        mad = statistics.median(abs_devs) * _MAD_SCALE
        spread = max(mad, _ROBUST_FLOOR_C)
        return {k: abs(v - med) / spread for k, v in active_means.items()}

    def evaluate_stack(
        self,
        summary: StackFoldSummary,
        curve_version: SinterCurveVersion,
        score_overrides: Mapping[str, float] | None = None,
    ) -> DriftFenceReport:
        """Compute stabilized risk weights and isolate outlier tiers beyond curve threshold."""
        self.sync_version(curve_version)
        active_means: dict[str, float] = {}
        raw_scores: dict[str, float] = {}

        for tid in sorted(summary.tier_results.keys()):
            tier = summary.tier_results[tid]
            if tier.is_empty or tier.active_count <= 0:
                continue
            active_means[tid] = tier.mean_temp_c
            if score_overrides is not None and tid in score_overrides:
                raw_scores[tid] = float(score_overrides[tid])
            else:
                temp_excess = abs(tier.mean_temp_c - curve_version.target_soak_c)
                density_gap = max(0.0, 0.99 - tier.mean_density) * 40.0
                raw_scores[tid] = temp_excess + density_gap + 0.5 * tier.temp_std_c

        active_weights, log_part = compute_stable_tier_weights(
            raw_scores,
            scale_temp=curve_version.drift_scale_temp,
        )
        robust_z_map = self._compute_robust_z(active_means, curve_version.target_soak_c)
        limit_z = max(curve_version.drift_limit_z, 0.1)

        assessments: dict[str, TierDriftAssessment] = {}
        all_weights: dict[str, float] = {}
        isolated: list[str] = []

        for tid in sorted(summary.tier_results.keys()):
            tier = summary.tier_results[tid]
            if tier.is_empty or tier.active_count <= 0:
                all_weights[tid] = 0.0
                assessments[tid] = TierDriftAssessment(
                    tier_id=tid,
                    active_count=0,
                    raw_drift_score=0.0,
                    normalized_weight=0.0,
                    robust_z_score=0.0,
                    is_isolated=False,
                    isolation_reason="empty_tier",
                )
                continue

            z_val = robust_z_map[tid]
            is_iso = z_val > limit_z
            reason = "thermal_outlier" if is_iso else "nominal"
            if is_iso:
                isolated.append(tid)
            w = active_weights[tid]
            all_weights[tid] = w
            assessments[tid] = TierDriftAssessment(
                tier_id=tid,
                active_count=tier.active_count,
                raw_drift_score=raw_scores[tid],
                normalized_weight=w,
                robust_z_score=z_val,
                is_isolated=is_iso,
                isolation_reason=reason,
            )

        weight_sum = dd_to_float(
            pairwise_dd_sum([(all_weights[k], 0.0) for k in sorted(all_weights.keys())])
        )
        report = DriftFenceReport(
            version_id=curve_version.version_id,
            epoch_id=self._epoch_id,
            assessments=assessments,
            tier_weights=all_weights,
            isolated_tiers=tuple(isolated),
            log_partition_index=log_part,
            weight_sum=weight_sum,
        )
        self._last_report = report
        return report
