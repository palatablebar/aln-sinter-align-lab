"""Unit tests for ram_stack_ingest causal watermark, masking, and canonical ordering."""

from __future__ import annotations

import math
import unittest

from aln_sinter_align.ram_stack_ingest import (
    AxialProbeSample,
    IngestPolicy,
    IngestValidationError,
    ProbeStatus,
    RamStackIngestor,
    parse_raw_samples,
)


def _make_sample(
    sample_id: str,
    tier_id: str = "T01",
    shard_id: str = "S0",
    ts_ms: int = 100_000,
    temp_c: float = 1850.5,
    is_spacer_pad: bool = False,
    probe_status: str = ProbeStatus.OK.value,
    sentinel_code: int = 0,
    density_ratio: float = 0.96,
) -> AxialProbeSample:
    return AxialProbeSample(
        sample_id=sample_id,
        furnace_id="HPF-01",
        shard_id=shard_id,
        tier_id=tier_id,
        event_ts_ms=ts_ms,
        temp_c=temp_c,
        ref_temp_c=1850.0,
        ram_mpa=30.0,
        density_ratio=density_ratio,
        is_spacer_pad=is_spacer_pad,
        probe_status=probe_status,
        sentinel_code=sentinel_code,
    )


class TestRamStackIngest(unittest.TestCase):
    def test_causal_watermark_quarantines_future_samples(self) -> None:
        ingestor = RamStackIngestor()
        samples = [
            _make_sample("a1", ts_ms=95_000),
            _make_sample("a2", ts_ms=100_000),
            _make_sample("future1", ts_ms=100_001, temp_c=1920.0),
            _make_sample("future2", ts_ms=120_000, temp_c=1700.0),
        ]
        res = ingestor.ingest(samples, watermark_ms=100_000)
        self.assertEqual(res.active_count, 2)
        self.assertEqual(res.future_count, 2)
        self.assertEqual([s.sample_id for s in res.future_quarantined], ["future1", "future2"])

    def test_spacer_fault_and_sentinel_masking(self) -> None:
        ingestor = RamStackIngestor()
        samples = [
            _make_sample("ok1", temp_c=1851.0),
            _make_sample("pad1", is_spacer_pad=True, temp_c=1850.0),
            _make_sample("open1", probe_status=ProbeStatus.OPEN_TC.value, temp_c=1850.0),
            _make_sample("sent1", temp_c=9999.0),
            _make_sample("nan1", temp_c=math.nan),
            _make_sample("code1", sentinel_code=7),
            _make_sample("dens1", density_ratio=2.1),
        ]
        res = ingestor.ingest(samples, watermark_ms=100_000)
        self.assertEqual(res.active_count, 1)
        self.assertEqual(res.masked_count, 6)
        self.assertTrue(all(r.active_mask == 0 and r.weight == 0.0 for r in res.masked_records))

    def test_canonical_ordering_is_order_independent(self) -> None:
        ingestor = RamStackIngestor()
        ordered = [
            _make_sample("s1", tier_id="T01", ts_ms=90_000),
            _make_sample("s2", tier_id="T01", ts_ms=91_000),
            _make_sample("s3", tier_id="T02", ts_ms=89_000),
            _make_sample("s4", tier_id="T02", ts_ms=92_000),
        ]
        reversed_in = list(reversed(ordered))
        r1 = ingestor.ingest(ordered, watermark_ms=100_000)
        r2 = ingestor.ingest(reversed_in, watermark_ms=100_000)
        self.assertEqual([r.canonical_key for r in r1.active_records], [r.canonical_key for r in r2.active_records])
        self.assertEqual(r1.batch_digest, r2.batch_digest)

    def test_late_arrival_detection_respects_policy_window(self) -> None:
        ingestor = RamStackIngestor(IngestPolicy(max_lateness_ms=5_000))
        samples = [
            _make_sample("ontime", ts_ms=96_000),
            _make_sample("late1", ts_ms=94_999),
            _make_sample("late_pad", ts_ms=80_000, is_spacer_pad=True),
        ]
        res = ingestor.ingest(samples, watermark_ms=100_000)
        self.assertEqual(res.late_count, 1)
        late_flags = {r.sample.sample_id: r.is_late for r in res.active_records}
        self.assertTrue(late_flags["late1"])
        self.assertFalse(late_flags["ontime"])

    def test_parse_raw_samples_and_validation_errors(self) -> None:
        parsed = parse_raw_samples(
            [{"sample_id": "x1", "tier_id": "T03", "event_ts_ms": 5000, "temp_c": 1849.2}]
        )
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].tier_id, "T03")
        with self.assertRaises(IngestValidationError):
            parse_raw_samples([{"sample_id": "x2", "event_ts_ms": 5000}])

    def test_partition_by_shard_and_slice_micro_batches(self) -> None:
        ingestor = RamStackIngestor()
        samples = [
            _make_sample("a", shard_id="S2"),
            _make_sample("b", shard_id="S0"),
            _make_sample("c", shard_id="S2"),
            _make_sample("d", shard_id="S1"),
        ]
        parts = ingestor.partition_by_shard(samples)
        self.assertEqual(list(parts.keys()), ["S0", "S1", "S2"])
        self.assertEqual(len(parts["S2"]), 2)
        batches = ingestor.slice_micro_batches(samples, batch_size=3)
        self.assertEqual([len(b) for b in batches], [3, 1])

    def test_slice_micro_batches_rejects_non_positive_size(self) -> None:
        ingestor = RamStackIngestor()
        with self.assertRaises(IngestValidationError):
            ingestor.slice_micro_batches([], batch_size=0)


if __name__ == "__main__":
    unittest.main()
