"""Unit tests for press_curve_step gradient accumulation, clipping, decay, and version isolation."""

from __future__ import annotations

import unittest

from aln_sinter_align.furnace_ver_wal import SinterCurveVersion
from aln_sinter_align.press_curve_step import PressCurveController
from aln_sinter_align.ram_stack_ingest import AxialProbeSample, RamStackIngestor
from aln_sinter_align.sinter_tier_fold import AxialFoldEngine


def _make_probe_set(n: int = 24) -> list[AxialProbeSample]:
    return [
        AxialProbeSample(
            sample_id=f"PS-{i:03d}",
            furnace_id="HPF-04",
            shard_id=f"S{i % 3}",
            tier_id=f"T{(i % 4) + 1:02d}",
            event_ts_ms=95_000 + i,
            temp_c=1850.0 + (i % 5) * 0.7 - 1.2,
            ref_temp_c=1850.0,
            ram_mpa=29.0 + (i % 3) * 0.4,
            density_ratio=0.93 + (i % 4) * 0.01,
        )
        for i in range(n)
    ]


class TestPressCurveStep(unittest.TestCase):
    def _delta_for(self, samples: list[AxialProbeSample], version_id: str = "v1"):
        ing = RamStackIngestor().ingest(samples, watermark_ms=100_000)
        return AxialFoldEngine().fold_records_to_delta(
            ing.active_records + ing.masked_records, "S0", version_id
        )

    def test_micro_batch_accumulation_equals_full_batch(self) -> None:
        ver = SinterCurveVersion(version_id="v1", curve_name="C1", grad_clip_norm=0.01)
        samples = _make_probe_set(24)
        ctrl_full = PressCurveController(ver)
        ctrl_full.accumulate_delta(self._delta_for(samples, ver.version_id), ver)
        rec_full = ctrl_full.apply_accumulated_step(ver)

        ctrl_micro = PressCurveController(ver)
        for chunk in RamStackIngestor().slice_micro_batches(samples, 5):
            ctrl_micro.accumulate_delta(self._delta_for(chunk, ver.version_id), ver)
        rec_micro = ctrl_micro.apply_accumulated_step(ver)

        self.assertTrue(rec_full.was_clipped)
        self.assertTrue(rec_micro.was_clipped)
        self.assertLess(abs(rec_full.press_setpoint_mpa - rec_micro.press_setpoint_mpa), 1e-12)
        self.assertLess(abs(rec_full.soak_trim_c - rec_micro.soak_trim_c), 1e-12)

    def test_norm_clipping_bounds_extreme_gradients(self) -> None:
        ver = SinterCurveVersion(version_id="v1", curve_name="Clip", grad_clip_norm=0.1, lr_step=1.0)
        extreme = [
            AxialProbeSample(
                sample_id="EX1",
                furnace_id="HPF-04",
                shard_id="S0",
                tier_id="T01",
                event_ts_ms=95_000,
                temp_c=1950.0,
                ref_temp_c=1850.0,
                ram_mpa=10.0,
                density_ratio=0.70,
            )
        ]
        ctrl = PressCurveController(ver)
        ctrl.accumulate_delta(self._delta_for(extreme), ver)
        receipt = ctrl.apply_accumulated_step(ver)
        self.assertTrue(receipt.was_clipped)
        self.assertAlmostEqual(receipt.clipped_grad_norm, 0.1, places=12)
        self.assertGreater(receipt.raw_grad_norm, 0.1)

    def test_exponential_decay_schedule_reduces_effective_lr(self) -> None:
        ver = SinterCurveVersion(version_id="v1", curve_name="Decay", lr_step=0.5, decay_rate=0.5)
        delta = self._delta_for(_make_probe_set(6))
        ctrl = PressCurveController(ver)
        ctrl.accumulate_delta(delta, ver)
        r1 = ctrl.apply_accumulated_step(ver)
        ctrl.accumulate_delta(delta, ver)
        r2 = ctrl.apply_accumulated_step(ver)
        self.assertAlmostEqual(r1.effective_lr, 0.5, places=12)
        self.assertAlmostEqual(r2.effective_lr, 0.25, places=12)

    def test_version_rollback_discards_stale_buffer(self) -> None:
        v1 = SinterCurveVersion(version_id="v1", curve_name="V1", base_press_mpa=30.0)
        v2 = SinterCurveVersion(version_id="v2", curve_name="V2", base_press_mpa=36.0)
        ctrl = PressCurveController(v2)
        ctrl.accumulate_delta(self._delta_for(_make_probe_set(8), "v2"), v2)
        self.assertEqual(ctrl.state().pending_active_count, 8)
        discarded = ctrl.sync_version(v1)
        self.assertTrue(discarded)
        st = ctrl.state()
        self.assertEqual(st.version_id, "v1")
        self.assertEqual(st.pending_active_count, 0)
        self.assertEqual(st.press_setpoint_mpa, 30.0)
        self.assertEqual(st.discarded_stale_buffers, 1)

    def test_masked_only_batch_is_safe_noop(self) -> None:
        ver = SinterCurveVersion(version_id="v1", curve_name="Noop", base_press_mpa=31.0)
        pad_only = [
            AxialProbeSample(
                sample_id="PAD1",
                furnace_id="HPF-04",
                shard_id="S0",
                tier_id="T01",
                event_ts_ms=95_000,
                temp_c=9999.0,
                ref_temp_c=1850.0,
                ram_mpa=0.0,
                density_ratio=0.0,
                is_spacer_pad=True,
            )
        ]
        ctrl = PressCurveController(ver)
        ctrl.accumulate_delta(self._delta_for(pad_only), ver)
        receipt = ctrl.apply_accumulated_step(ver)
        self.assertFalse(receipt.was_applied)
        self.assertEqual(receipt.press_setpoint_mpa, 31.0)

    def test_excluded_outlier_tiers_do_not_affect_gradient(self) -> None:
        ver = SinterCurveVersion(version_id="v1", curve_name="Iso")
        normal = _make_probe_set(8)
        outlier = AxialProbeSample(
            sample_id="OUT1",
            furnace_id="HPF-04",
            shard_id="S0",
            tier_id="T99",
            event_ts_ms=95_100,
            temp_c=2100.0,
            ref_temp_c=1850.0,
            ram_mpa=5.0,
            density_ratio=0.5,
        )
        c1 = PressCurveController(ver)
        c1.accumulate_delta(self._delta_for(normal), ver)
        r1 = c1.apply_accumulated_step(ver)

        c2 = PressCurveController(ver)
        c2.accumulate_delta(self._delta_for(normal + [outlier]), ver, excluded_tiers=frozenset({"T99"}))
        r2 = c2.apply_accumulated_step(ver)
        self.assertAlmostEqual(r1.press_setpoint_mpa, r2.press_setpoint_mpa, places=12)

    def test_pressure_setpoint_clamped_within_hydraulic_envelope(self) -> None:
        ver = SinterCurveVersion(version_id="v1", curve_name="Clamp", base_press_mpa=79.5, lr_step=50.0, grad_clip_norm=5.0)
        delta = self._delta_for(_make_probe_set(4))
        ctrl = PressCurveController(ver)
        ctrl.accumulate_delta(delta, ver)
        receipt = ctrl.apply_accumulated_step(ver)
        self.assertLessEqual(receipt.press_setpoint_mpa, 80.0)
        self.assertGreaterEqual(receipt.press_setpoint_mpa, 5.0)


if __name__ == "__main__":
    unittest.main()
