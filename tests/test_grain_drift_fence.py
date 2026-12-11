"""Unit tests for grain_drift_fence overflow-safe weighting and outlier isolation."""

from __future__ import annotations

import math
import unittest

from aln_sinter_align.furnace_ver_wal import SinterCurveVersion
from aln_sinter_align.grain_drift_fence import (
    GrainDriftMonitor,
    compute_stable_tier_weights,
)
from aln_sinter_align.sinter_tier_fold import StackFoldSummary, TierAggregateResult


def _make_summary(tier_specs: list[tuple[str, int, float, float]]) -> StackFoldSummary:
    tiers: dict[str, TierAggregateResult] = {}
    for tid, cnt, temp, dens in tier_specs:
        tiers[tid] = TierAggregateResult(
            tier_id=tid,
            active_count=cnt,
            masked_count=0,
            mean_temp_c=temp,
            temp_variance_c2=0.1 if cnt > 0 else 0.0,
            temp_std_c=math.sqrt(0.1) if cnt > 0 else 0.0,
            axial_delta_c=(temp - 1850.0) if cnt > 0 else 0.0,
            mean_ram_mpa=30.0 if cnt > 0 else 0.0,
            mean_density=dens,
            is_empty=(cnt == 0),
        )
    return StackFoldSummary(
        tier_results=tiers,
        total_active_count=sum(c for _, c, _, _ in tier_specs),
        total_masked_count=0,
        stack_axial_span_c=0.0,
        stack_mean_temp_c=1850.0,
        canonical_digest="synthetic-digest",
    )


class TestGrainDriftFence(unittest.TestCase):
    def test_extreme_scores_no_overflow_or_underflow(self) -> None:
        high_weights, high_lp = compute_stable_tier_weights(
            {"T01": 1500.0, "T02": 1498.5, "T03": -1500.0},
            scale_temp=1.0,
        )
        self.assertTrue(math.isfinite(high_lp))
        self.assertAlmostEqual(sum(high_weights.values()), 1.0, places=12)
        self.assertGreater(high_weights["T01"], high_weights["T02"])
        self.assertLess(high_weights["T03"], 1e-12)

        low_weights, low_lp = compute_stable_tier_weights(
            {"T01": -1200.0, "T02": -1201.0},
            scale_temp=1.0,
        )
        self.assertTrue(math.isfinite(low_lp))
        self.assertAlmostEqual(sum(low_weights.values()), 1.0, places=12)
        self.assertTrue(all(math.isfinite(w) for w in low_weights.values()))

    def test_shift_invariance_of_normalized_weights(self) -> None:
        w1, _ = compute_stable_tier_weights({"T01": 1.0, "T02": 2.5, "T03": 4.0}, scale_temp=1.5)
        w2, _ = compute_stable_tier_weights({"T01": 1001.0, "T02": 1002.5, "T03": 1004.0}, scale_temp=1.5)
        for k in w1:
            self.assertAlmostEqual(w1[k], w2[k], places=12)

    def test_outlier_tier_isolation_by_curve_threshold(self) -> None:
        ver = SinterCurveVersion(version_id="v1", curve_name="Tight", drift_limit_z=3.0)
        summary = _make_summary(
            [
                ("T01", 10, 1850.1, 0.97),
                ("T02", 10, 1850.0, 0.97),
                ("T03", 10, 1849.9, 0.97),
                ("T04", 10, 1850.2, 0.97),
                ("T05", 10, 1868.5, 0.91),
            ]
        )
        monitor = GrainDriftMonitor(ver)
        rep = monitor.evaluate_stack(summary, ver)
        self.assertEqual(rep.isolated_tiers, ("T05",))
        self.assertTrue(rep.assessments["T05"].is_isolated)
        self.assertAlmostEqual(rep.weight_sum, 1.0, places=12)

    def test_empty_tiers_receive_zero_weight(self) -> None:
        ver = SinterCurveVersion(version_id="v1", curve_name="Empty")
        summary = _make_summary(
            [
                ("T01", 8, 1850.0, 0.97),
                ("T02", 0, 0.0, 0.0),
                ("T03", 8, 1851.0, 0.96),
            ]
        )
        rep = GrainDriftMonitor(ver).evaluate_stack(summary, ver)
        self.assertEqual(rep.tier_weights["T02"], 0.0)
        self.assertEqual(rep.assessments["T02"].isolation_reason, "empty_tier")
        self.assertAlmostEqual(rep.weight_sum, 1.0, places=12)

    def test_version_switch_increments_drift_epoch_and_updates_threshold(self) -> None:
        v_loose = SinterCurveVersion(version_id="v1", curve_name="Loose", drift_limit_z=25.0)
        v_strict = SinterCurveVersion(version_id="v2", curve_name="Strict", drift_limit_z=2.0)
        summary = _make_summary(
            [
                ("T01", 5, 1850.0, 0.97),
                ("T02", 5, 1850.1, 0.97),
                ("T03", 5, 1850.0, 0.97),
                ("T04", 5, 1858.0, 0.95),
            ]
        )
        mon = GrainDriftMonitor(v_loose)
        r1 = mon.evaluate_stack(summary, v_loose)
        self.assertEqual(r1.isolated_tiers, ())
        r2 = mon.evaluate_stack(summary, v_strict)
        self.assertEqual(r2.isolated_tiers, ("T04",))
        self.assertGreater(r2.epoch_id, r1.epoch_id)

    def test_score_overrides_handle_extreme_spike_values(self) -> None:
        ver = SinterCurveVersion(version_id="v1", curve_name="Spike")
        summary = _make_summary([("T01", 4, 1850.0, 0.97), ("T02", 4, 1850.0, 0.97)])
        rep = GrainDriftMonitor(ver).evaluate_stack(
            summary, ver, score_overrides={"T01": 5000.0, "T02": -5000.0}
        )
        self.assertAlmostEqual(rep.tier_weights["T01"], 1.0, places=12)
        self.assertTrue(math.isfinite(rep.log_partition_index))

    def test_empty_score_map_returns_zero_index(self) -> None:
        weights, lp = compute_stable_tier_weights({})
        self.assertEqual(weights, {})
        self.assertEqual(lp, 0.0)


if __name__ == "__main__":
    unittest.main()
