"""Unit tests for sinter_parity_bench five-mode parity, fault replay, and O(N) memory."""

from __future__ import annotations

import unittest

from aln_sinter_align.sinter_parity_bench import (
    SinterParityBench,
    generate_synthetic_sinter_samples,
)


class TestSinterParityBench(unittest.TestCase):
    def test_synthetic_generator_is_deterministic_and_bounded(self) -> None:
        s1 = generate_synthetic_sinter_samples(num_items=60, seed=1234)
        s2 = generate_synthetic_sinter_samples(num_items=60, seed=1234)
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1), 60)

    def test_five_mode_parity_audit_passes(self) -> None:
        wm = 1_700_000_100_000
        samples = generate_synthetic_sinter_samples(num_items=96, watermark_ms=wm, seed=9915)
        rep = SinterParityBench().verify_five_mode_parity(samples, watermark_ms=wm)
        self.assertTrue(rep.passed)
        self.assertLess(rep.max_temp_delta, 1e-12)
        self.assertLess(rep.max_var_delta, 1e-12)
        self.assertLess(rep.max_press_delta, 1e-12)
        self.assertLess(rep.max_weight_delta, 1e-12)
        self.assertEqual(len(rep.modes_checked), 6)

    def test_high_baseline_five_mode_parity_passes(self) -> None:
        wm = 1_700_000_100_000
        samples = generate_synthetic_sinter_samples(
            num_items=72, base_temp_c=1e8, watermark_ms=wm, seed=404
        )
        rep = SinterParityBench().verify_five_mode_parity(samples, watermark_ms=wm)
        self.assertTrue(rep.passed)
        self.assertLess(rep.max_var_delta, 1e-12)

    def test_fault_replay_suite_passes_all_invariants(self) -> None:
        rep = SinterParityBench().run_fault_replay(seed=9915)
        self.assertTrue(rep.all_passed)
        self.assertTrue(rep.idempotent_replay_ok)
        self.assertTrue(rep.conflict_guard_ok)
        self.assertTrue(rep.optimistic_lock_ok)
        self.assertTrue(rep.retraction_ok)
        self.assertTrue(rep.rollback_isolation_ok)
        self.assertLess(rep.retraction_max_delta, 1e-12)

    def test_streaming_memory_scales_linearly(self) -> None:
        rep = SinterParityBench().run_benchmark(items=100, batches=5)
        self.assertTrue(rep.linear_memory_ok)
        self.assertGreater(rep.throughput_items_per_sec, 0.0)
        self.assertGreater(rep.peak_mem_kib, 0.0)
        self.assertLessEqual(rep.memory_growth_ratio, 2.6)

    def test_report_serialization_contains_expected_keys(self) -> None:
        rep = SinterParityBench().run_benchmark(items=60, batches=4).to_dict()
        for key in ("items", "batches", "throughput_items_per_sec", "p95_batch_latency_ms", "peak_mem_kib"):
            self.assertIn(key, rep)


if __name__ == "__main__":
    unittest.main()
