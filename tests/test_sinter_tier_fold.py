"""Unit tests for sinter_tier_fold five-mode equivalence, masking, and retraction."""

from __future__ import annotations

import random
import unittest

from aln_sinter_align.ram_stack_ingest import AxialProbeSample, ProbeStatus, RamStackIngestor
from aln_sinter_align.sinter_tier_fold import (
    AxialFoldEngine,
    FoldInvariantError,
    ShardFoldDelta,
    TierFoldAccumulator,
    finalize_tier_accumulator,
    merge_tier_accumulators,
    retract_tier_accumulator,
)


def _build_samples(n: int = 48, seed: int = 17) -> list[AxialProbeSample]:
    rng = random.Random(seed)
    out: list[AxialProbeSample] = []
    for i in range(n):
        out.append(
            AxialProbeSample(
                sample_id=f"F-{i:04d}",
                furnace_id="HPF-03",
                shard_id=f"S{i % 4}",
                tier_id=f"T{(i % 4) + 1:02d}",
                event_ts_ms=90_000 + i * 10,
                temp_c=1850.0 + (i % 4) * 0.6 + rng.uniform(-0.4, 0.4),
                ref_temp_c=1850.0,
                ram_mpa=30.0 + rng.uniform(-0.8, 0.8),
                density_ratio=0.95 + rng.uniform(0.0, 0.03),
            )
        )
    return out


class TestSinterTierFold(unittest.TestCase):
    def _fold_batches(self, batches: list[list[AxialProbeSample]], wm: int = 100_000):
        ing = RamStackIngestor()
        eng = AxialFoldEngine()
        for idx, chunk in enumerate(batches):
            res = ing.ingest(chunk, watermark_ms=wm)
            delta = eng.fold_records_to_delta(res.active_records + res.masked_records, f"B{idx}", "v1")
            eng.apply_delta(delta)
        return eng.summarize()

    def test_five_mode_batch_and_shard_equivalence(self) -> None:
        samples = _build_samples(60, seed=101)
        ing = RamStackIngestor()
        full = self._fold_batches([samples])
        single = self._fold_batches([[s] for s in samples])
        micro = self._fold_batches(ing.slice_micro_batches(samples, 7))
        shuffled = list(samples)
        random.Random(99).shuffle(shuffled)
        shuf = self._fold_batches(ing.slice_micro_batches(shuffled, 5))
        sharded = self._fold_batches(list(ing.partition_by_shard(samples).values()))

        for mode_sum in (single, micro, shuf, sharded):
            self.assertEqual(full.total_active_count, mode_sum.total_active_count)
            self.assertLess(abs(full.stack_mean_temp_c - mode_sum.stack_mean_temp_c), 1e-12)
            for tid, ref in full.tier_results.items():
                got = mode_sum.tier_results[tid]
                self.assertLess(abs(ref.mean_temp_c - got.mean_temp_c), 1e-12)
                self.assertLess(abs(ref.temp_variance_c2 - got.temp_variance_c2), 1e-12)
                self.assertLess(abs(ref.mean_ram_mpa - got.mean_ram_mpa), 1e-12)
                self.assertLess(abs(ref.mean_density - got.mean_density), 1e-12)
            self.assertEqual(full.canonical_digest, mode_sum.canonical_digest)

    def test_padded_spacer_zero_contribution_invariance(self) -> None:
        samples = _build_samples(32, seed=21)
        pads = [
            AxialProbeSample(
                sample_id=f"PAD-{i}",
                furnace_id="HPF-03",
                shard_id="SPAD",
                tier_id=f"T{(i % 4) + 1:02d}",
                event_ts_ms=91_000 + i,
                temp_c=9999.0,
                ref_temp_c=1850.0,
                ram_mpa=0.0,
                density_ratio=0.0,
                is_spacer_pad=True,
                probe_status=ProbeStatus.PAD.value,
            )
            for i in range(12)
        ]
        clean = self._fold_batches([samples])
        padded = self._fold_batches([samples + pads])
        self.assertEqual(clean.canonical_digest, padded.canonical_digest)
        self.assertEqual(padded.total_masked_count, 12)
        for tid, ref in clean.tier_results.items():
            self.assertEqual(ref.mean_temp_c, padded.tier_results[tid].mean_temp_c)
            self.assertEqual(ref.temp_variance_c2, padded.tier_results[tid].temp_variance_c2)

    def test_retract_shard_delta_restores_exact_state(self) -> None:
        samples = _build_samples(40, seed=55)
        ing = RamStackIngestor()
        shards = ing.partition_by_shard(samples)
        eng = AxialFoldEngine()
        ref = AxialFoldEngine()
        retract_delta = None
        for sid, chunk in shards.items():
            res = ing.ingest(chunk, watermark_ms=100_000)
            delta = eng.fold_records_to_delta(res.active_records, sid, "v1")
            eng.apply_delta(delta)
            if sid == "S3":
                retract_delta = delta
            else:
                ref.apply_delta(delta)
        assert retract_delta is not None
        after_retract = eng.retract_delta(retract_delta)
        ref_sum = ref.summarize()
        self.assertEqual(after_retract.canonical_digest, ref_sum.canonical_digest)
        for tid, rt in ref_sum.tier_results.items():
            self.assertLess(abs(rt.mean_temp_c - after_retract.tier_results[tid].mean_temp_c), 1e-12)
            self.assertLess(abs(rt.temp_variance_c2 - after_retract.tier_results[tid].temp_variance_c2), 1e-12)

    def test_retract_to_empty_resets_tier_cleanly(self) -> None:
        samples = _build_samples(8, seed=7)
        ing = RamStackIngestor()
        eng = AxialFoldEngine()
        res = ing.ingest(samples, watermark_ms=100_000)
        delta = eng.fold_records_to_delta(res.active_records, "S0", "v1")
        eng.apply_delta(delta)
        empty = eng.retract_delta(delta)
        self.assertEqual(empty.total_active_count, 0)
        self.assertTrue(all(t.is_empty for t in empty.tier_results.values()))

    def test_tier_mismatch_and_over_retract_raise_invariant_error(self) -> None:
        a = TierFoldAccumulator(tier_id="T01", active_count=1, anchor_temp_c=1850.0)
        b = TierFoldAccumulator(tier_id="T02", active_count=1, anchor_temp_c=1850.0)
        with self.assertRaises(FoldInvariantError):
            merge_tier_accumulators(a, b)
        with self.assertRaises(FoldInvariantError):
            retract_tier_accumulator(TierFoldAccumulator(tier_id="T01", active_count=1), TierFoldAccumulator(tier_id="T01", active_count=2))

    def test_shard_delta_serialization_roundtrip(self) -> None:
        samples = _build_samples(12, seed=9)
        ing = RamStackIngestor()
        eng = AxialFoldEngine()
        res = ing.ingest(samples, watermark_ms=100_000)
        delta = eng.fold_records_to_delta(res.active_records, "S0", "v1", segment_tag="soak-A")
        rebuilt = ShardFoldDelta.from_dict(delta.to_dict())
        self.assertEqual(delta.segment_tag, rebuilt.segment_tag)
        self.assertEqual(delta.active_count, rebuilt.active_count)
        self.assertEqual(delta.tier_deltas, rebuilt.tier_deltas)

    def test_empty_accumulator_finalizes_safely(self) -> None:
        empty = finalize_tier_accumulator(TierFoldAccumulator(tier_id="T99", active_count=0, masked_count=3))
        self.assertTrue(empty.is_empty)
        self.assertEqual(empty.mean_temp_c, 0.0)
        self.assertEqual(empty.masked_count, 3)


if __name__ == "__main__":
    unittest.main()
