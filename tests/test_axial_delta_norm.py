"""Unit tests for axial_delta_norm high-baseline centering and zero-variance guards."""

from __future__ import annotations

import math
import unittest

from aln_sinter_align.axial_delta_norm import (
    AxialNormalizer,
    NormalizationConfig,
    dd_add,
    dd_reanchor_moments,
    dd_sub,
    dd_to_float,
    pairwise_dd_sum,
)
from aln_sinter_align.ram_stack_ingest import AxialProbeSample, RamStackIngestor


def _ingest_temps(
    tier_temps: list[tuple[str, float, bool]],
    watermark_ms: int = 100_000,
):
    samples = [
        AxialProbeSample(
            sample_id=f"P{i:03d}",
            furnace_id="HPF-02",
            shard_id="S0",
            tier_id=tid,
            event_ts_ms=99_000 + i,
            temp_c=temp,
            ref_temp_c=1850.0,
            ram_mpa=30.0,
            density_ratio=0.97,
            is_spacer_pad=pad,
        )
        for i, (tid, temp, pad) in enumerate(tier_temps)
    ]
    res = RamStackIngestor().ingest(samples, watermark_ms=watermark_ms)
    return res.active_records + res.masked_records


class TestAxialDeltaNorm(unittest.TestCase):
    def test_high_baseline_cancellation_resistance(self) -> None:
        base = 1e8
        offsets = [1.0, 2.0, 3.0, 4.0, 5.0]
        recs = _ingest_temps([("T01", base + d, False) for d in offsets])
        norm = AxialNormalizer()
        moments = norm.compute_tier_moments(recs)["T01"]
        expected_mean = base + 3.0
        expected_var = 2.0
        self.assertAlmostEqual(moments.mean_temp_c, expected_mean, places=10)
        self.assertLess(abs(moments.variance_c2 - expected_var) / expected_var, 1e-12)
        self.assertFalse(moments.is_zero_variance)

    def test_zero_variance_and_empty_tier_guards(self) -> None:
        recs = _ingest_temps(
            [
                ("T_CONST", 1850.0, False),
                ("T_CONST", 1850.0, False),
                ("T_SINGLE", 1852.5, False),
                ("T_EMPTY", 9999.0, True),
            ]
        )
        norm = AxialNormalizer()
        out = norm.normalize_records(recs)
        self.assertTrue(out.tier_moments["T_CONST"].is_zero_variance)
        self.assertTrue(out.tier_moments["T_SINGLE"].is_zero_variance)
        self.assertTrue(out.tier_moments["T_EMPTY"].is_empty)
        for rec in out.normalized_records:
            self.assertTrue(math.isfinite(rec.z_score))
            self.assertEqual(rec.z_score, 0.0)

    def test_masked_records_have_zero_contribution_to_moments(self) -> None:
        clean_recs = _ingest_temps([("T01", 1848.0, False), ("T01", 1852.0, False)])
        padded_recs = _ingest_temps(
            [
                ("T01", 1848.0, False),
                ("T01", 1852.0, False),
                ("T01", 5000.0, True),
                ("T01", -500.0, True),
            ]
        )
        norm = AxialNormalizer()
        m_clean = norm.compute_tier_moments(clean_recs)["T01"]
        m_pad = norm.compute_tier_moments(padded_recs)["T01"]
        self.assertEqual(m_clean.mean_temp_c, m_pad.mean_temp_c)
        self.assertEqual(m_clean.variance_c2, m_pad.variance_c2)
        self.assertEqual(m_pad.masked_count, 2)

    def test_z_score_clipping_and_symmetry(self) -> None:
        recs = _ingest_temps([("T01", 1840.0, False), ("T01", 1860.0, False)])
        norm = AxialNormalizer(NormalizationConfig(clip_z_limit=0.8))
        out = norm.normalize_records(recs)
        zs = [r.z_score for r in out.normalized_records]
        self.assertEqual(zs, [-0.8, 0.8])

    def test_compensated_dd_addition_preserves_small_residuals(self) -> None:
        big = (1e12, 0.0)
        tiny = (1e-4, 0.0)
        total = dd_add(dd_add(big, tiny), (-1e12, 0.0))
        self.assertAlmostEqual(dd_to_float(total), 1e-4, places=15)
        diff = dd_sub((1850.25, 0.0), (1850.0, 0.0))
        self.assertAlmostEqual(dd_to_float(diff), 0.25, places=15)

    def test_pairwise_dd_sum_and_reanchor_exactness(self) -> None:
        vals = [(1e-5, 0.0) for _ in range(100)]
        s = pairwise_dd_sum(vals)
        self.assertAlmostEqual(dd_to_float(s), 1e-3, places=15)
        s1_new, s2_new = dd_reanchor_moments(
            count=2,
            old_anchor=1850.0,
            sum_dx=(2.0, 0.0),
            sum_dx2=(2.0, 0.0),
            new_anchor=1849.0,
        )
        self.assertAlmostEqual(dd_to_float(s1_new), 4.0, places=12)
        self.assertAlmostEqual(dd_to_float(s2_new), 8.0, places=12)

    def test_precomputed_moments_reuse_matches_direct(self) -> None:
        recs = _ingest_temps([("T01", 1849.0, False), ("T01", 1851.0, False), ("T02", 1855.0, False)])
        norm = AxialNormalizer()
        moments = norm.compute_tier_moments(recs)
        r1 = norm.normalize_records(recs)
        r2 = norm.normalize_records(recs, precomputed_moments=moments)
        self.assertEqual(r1.normalized_records, r2.normalized_records)


if __name__ == "__main__":
    unittest.main()
