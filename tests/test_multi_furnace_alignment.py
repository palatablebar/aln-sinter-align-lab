"""Tests for multi-furnace / multi-segment cell isolation, fault/late invariance,
adaptive packing, concurrent out-of-order restart resume, and HTTP/CLI surfaces."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

from aln_sinter_align.cli import run_cli
from aln_sinter_align.coordinator import AlnSinterCoordinator
from aln_sinter_align.http_api import SinterHttpRouter
from aln_sinter_align.mixed_scenario import (
    TOLERANCE,
    compute_cell_reference,
    generate_multi_furnace_dataset,
    run_mixed_alignment_scenario,
    run_packing_benchmark,
)
from aln_sinter_align.ram_stack_ingest import (
    AdaptivePackPlanner,
    AxialProbeSample,
    CellCoordinate,
    IngestPolicy,
    RamStackIngestor,
)
from aln_sinter_align.sinter_tier_fold import CellFoldRegistry


WM = 1_700_000_100_000


def _mixed_payload(commit_key: str) -> bytes:
    """Two furnaces x two segments sharing tier ids T01/T02 with distinct temps."""
    rows = []
    plan = {
        ("HPF-01", "HEAT"): 1820.0,
        ("HPF-01", "SOAK"): 1850.0,
        ("HPF-02", "HEAT"): 1824.0,
        ("HPF-02", "SOAK"): 1854.0,
    }
    idx = 0
    for (furnace, segment), base in plan.items():
        for tier, off in (("T01", -0.6), ("T02", 0.6)):
            rows.append(
                {
                    "sample_id": f"{commit_key}-{idx}",
                    "furnace_id": furnace,
                    "segment_id": segment,
                    "shard_id": "S0",
                    "tier_id": tier,
                    "event_ts_ms": WM - 1000 + idx,
                    "temp_c": base + off,
                    "ref_temp_c": base,
                    "ram_mpa": 30.0,
                    "density_ratio": 0.96,
                }
            )
            idx += 1
    # Pollution that must contribute nothing.
    rows.extend(
        [
            {
                "sample_id": f"{commit_key}-pad", "furnace_id": "HPF-01",
                "segment_id": "SOAK", "tier_id": "T01", "event_ts_ms": WM - 500,
                "temp_c": 9999.0, "is_spacer_pad": True,
            },
            {
                "sample_id": f"{commit_key}-open", "furnace_id": "HPF-02",
                "segment_id": "SOAK", "tier_id": "T01", "event_ts_ms": WM - 600,
                "temp_c": 1854.0, "probe_status": "OPEN_TC",
            },
            {
                "sample_id": f"{commit_key}-late", "furnace_id": "HPF-01",
                "segment_id": "HEAT", "tier_id": "T01", "event_ts_ms": WM - 120_000,
                "temp_c": 1999.0, "ram_mpa": 99.0,
            },
        ]
    )
    return json.dumps(
        {"commit_key": commit_key, "watermark_ms": WM, "step_commit": True, "samples": rows}
    ).encode("utf-8")


class TestCellCoordinateAndPlanner(unittest.TestCase):
    def test_coordinate_key_roundtrip_and_qualified_tier(self) -> None:
        coord = CellCoordinate("HPF-01", "SOAK")
        self.assertIn("\x1f", coord.key)
        self.assertEqual(CellCoordinate.parse(coord.key), coord)
        self.assertTrue(coord.commit_suffix().startswith("HPF-01__SOAK-"))
        self.assertTrue(coord.qualified_tier_key("T01").endswith("\x1fT01"))
        # Same tier label in different cells is a different coordinate.
        self.assertNotEqual(
            CellCoordinate("HPF-01", "SOAK").qualified_tier_key("T01"),
            CellCoordinate("HPF-02", "SOAK").qualified_tier_key("T01"),
        )

    def test_planner_decisions(self) -> None:
        planner = AdaptivePackPlanner()
        single = [
            AxialProbeSample(f"s{i}", "HPF-01", "S0", "T01", WM - i, 1850.0, 1850.0, 30.0, 0.96)
            for i in range(5)
        ]
        self.assertEqual(planner.plan(single).action, "single_cell")

        mixed = []
        for fi, furnace in enumerate(("HPF-01", "HPF-02", "HPF-03")):
            for si, segment in enumerate(("HEAT", "SOAK")):
                for i in range(20):
                    mixed.append(
                        AxialProbeSample(
                            f"m-{fi}-{si}-{i}", furnace, f"S{i % 3}", f"T{i % 4 + 1:02d}",
                            WM - i, 1840.0 + fi * 3 + si * 10, 1840.0, 30.0, 0.96,
                            segment_id=segment,
                        )
                    )
        decision = planner.plan(mixed)
        self.assertEqual(decision.action, "mixed_pack")
        self.assertEqual(decision.cell_count, 6)
        self.assertEqual(decision.estimated_commit_batches, 1)

        forced = planner.plan(mixed, force_split=True)
        self.assertEqual(forced.action, "split_by_cell")
        self.assertEqual(len(forced.split_cell_keys), 6)

        huge = [
            AxialProbeSample(
                f"h{i}", f"HPF-{i % 24:02d}", "S0", f"T{i % 8 + 1:02d}", WM - 10,
                1850.0, 1850.0, 30.0, 0.96, segment_id=f"SEG{i % 5}",
            )
            for i in range(24 * 12)
        ]
        self.assertEqual(planner.plan(huge).action, "split_by_cell")
        # Feedback: observed p95 above the policy budget forces splitting.
        feedback = planner.plan(mixed, observed_p95_ms=999.0)
        self.assertEqual(feedback.action, "split_by_cell")
        self.assertIn("latency", feedback.reason)
        self.assertEqual(planner.summarize_decisions()["split_by_cell"], 3)


class TestOverdueAndMaskPolicy(unittest.TestCase):
    def _samples(self) -> list[AxialProbeSample]:
        return [
            AxialProbeSample("ok", "HPF-01", "S0", "T01", WM - 1000, 1850.4, 1850.0, 30.0, 0.96),
            AxialProbeSample(
                "late", "HPF-01", "S0", "T01", WM - 120_000, 1999.0, 1850.0, 99.0, 0.1,
            ),
            AxialProbeSample(
                "pad", "HPF-01", "S0", "T01", WM - 120_000, 9999.0, 1850.0, 0.0, 0.0,
                is_spacer_pad=True, probe_status="PAD",
            ),
        ]

    def test_default_policy_still_flags_late_but_keeps_active(self) -> None:
        res = RamStackIngestor(IngestPolicy(max_lateness_ms=30_000)).ingest(self._samples(), WM)
        self.assertEqual(res.active_count, 2)  # ok + late (pad masked)
        self.assertEqual(res.late_count, 1)
        late_rec = [r for r in res.active_records if r.sample.sample_id == "late"][0]
        self.assertTrue(late_rec.is_late)

    def test_strict_policy_excludes_overdue_arrivals(self) -> None:
        res = RamStackIngestor(IngestPolicy(exclude_late=True)).ingest(self._samples(), WM)
        self.assertEqual(res.active_count, 1)
        self.assertEqual(res.overdue_count, 1)
        reasons = {r.sample.sample_id: r.mask_reason for r in res.masked_records}
        self.assertEqual(reasons["late"], "late_overdue")
        self.assertEqual(reasons["pad"], "spacer_pad")
        # The overdue extreme record must not enter the folded moment stream.
        self.assertEqual([r.sample.sample_id for r in res.active_records], ["ok"])

    def test_cell_aware_digest_is_order_independent(self) -> None:
        samples = generate_multi_furnace_dataset(
            furnaces=("HPF-01", "HPF-02"), segments=("HEAT", "SOAK"),
            num_tiers=4, per_cell=12, seed=7, include_pollution=False,
        ).good_samples
        ing = RamStackIngestor()
        d1 = ing.ingest(list(samples), WM).batch_digest
        shuffled = list(samples)
        import random

        random.Random(3).shuffle(shuffled)
        d2 = ing.ingest(shuffled, WM).batch_digest
        self.assertEqual(d1, d2)


class TestCellFoldRegistryParity(unittest.TestCase):
    def test_mixed_registry_matches_per_cell_whole_batches(self) -> None:
        ds = generate_multi_furnace_dataset(
            furnaces=("HPF-01", "HPF-02"), segments=("HEAT", "SOAK"),
            num_tiers=6, per_cell=24, seed=11, include_pollution=False,
        )
        ing = RamStackIngestor()
        registry = CellFoldRegistry()
        all_records = ing.ingest(list(ds.good_samples), WM)
        result = all_records
        records = result.active_records + result.masked_records
        groups: dict[CellCoordinate, list] = {}
        for rec in records:
            groups.setdefault(CellCoordinate(rec.sample.furnace_id, rec.sample.segment_id), []).append(rec)
        deltas = []
        for coord, recs in sorted(groups.items(), key=lambda kv: kv[0].key):
            delta = registry.fold_delta(coord, recs, "MIX", "v1")
            deltas.append(delta)
        summaries = registry.apply_bundle(registry.build_bundle("v1", deltas))

        for coord in ds.coordinates:
            ref = compute_cell_reference(coord, ds.cell_samples[coord], WM)
            got = summaries[coord.key]
            self.assertEqual(got.canonical_digest, ref.digest)
            for tid, mean in ref.mean_by_tier.items():
                self.assertLess(abs(got.tier_results[tid].mean_temp_c - mean), TOLERANCE)

    def test_bundle_retraction_restores_empty_cells(self) -> None:
        ds = generate_multi_furnace_dataset(
            furnaces=("HPF-01",), segments=("HEAT", "SOAK"),
            num_tiers=4, per_cell=12, seed=5, include_pollution=False,
        )
        ing = RamStackIngestor()
        registry = CellFoldRegistry()
        deltas = []
        for coord in ds.coordinates:
            res = ing.ingest(ds.cell_samples[coord], WM)
            delta = registry.fold_delta(
                coord, res.active_records + res.masked_records, "B", "v1"
            )
            registry.apply_delta(delta)
            deltas.append(delta)
        bundle = registry.build_bundle("v1", deltas)
        self.assertEqual(registry.total_active_count(), len(ds.good_samples))
        registry.retract_bundle(bundle)
        self.assertEqual(registry.total_active_count(), 0)
        self.assertTrue(all(s.total_active_count == 0 for s in registry.summarize_all().values()))


class TestCoordinatorMultiFurnaceAcceptance(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self._tmp.name, "multi.db")
        self.ds = generate_multi_furnace_dataset(
            furnaces=("HPF-01", "HPF-02", "HPF-03"),
            segments=("HEAT", "SOAK"),
            num_tiers=8, per_cell=24, seed=20261211,
        )
        self.refs = {
            c.key: compute_cell_reference(c, self.ds.cell_samples[c], WM)
            for c in self.ds.coordinates
        }

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _assert_cells_match_reference(self, cells: dict, *, press: bool = True) -> None:
        for key, ref in self.refs.items():
            cell = cells[key]
            self.assertEqual(cell["furnace_id"], ref.coordinate.furnace_id)
            self.assertEqual(cell["segment_id"], ref.coordinate.segment_id)
            for tid, mean in ref.mean_by_tier.items():
                tier = cell["tiers"][tid]
                self.assertLess(abs(tier["mean_temp_c"] - mean), TOLERANCE, key)
                self.assertLess(abs(tier["temp_variance_c2"] - ref.var_by_tier[tid]), TOLERANCE, key)
                self.assertLess(abs(tier["axial_delta_c"] - ref.delta_by_tier[tid]), TOLERANCE, key)
            if press:
                self.assertLess(
                    abs(cell["press_state"]["press_setpoint_mpa"] - ref.press_mpa),
                    TOLERANCE,
                    f"press mismatch for {key}",
                )

    def test_one_shot_mixed_batch_matches_each_cell_whole_batch(self) -> None:
        coord = AlnSinterCoordinator(self.db)
        try:
            res = coord.process_stack_batch(
                list(self.ds.good_samples), "mixed-one", watermark_ms=WM, step_commit=True
            )
            self.assertFalse(res["idempotent_replay"])
            self.assertEqual(res["cell_count"], 6)
            state = coord.get_state_snapshot()
            self.assertEqual(state["cell_count"], 6)
            self._assert_cells_match_reference(state["cells"])
        finally:
            coord.close()

    def test_pollution_and_overdue_do_not_change_deltas_or_pressure(self) -> None:
        clean_db = os.path.join(self._tmp.name, "clean.db")
        poll_db = os.path.join(self._tmp.name, "polluted.db")

        coord_clean = AlnSinterCoordinator(clean_db)
        try:
            coord_clean.process_stack_batch(
                list(self.ds.good_samples), "clean", watermark_ms=WM, step_commit=True
            )
            clean_state = coord_clean.get_state_snapshot()
        finally:
            coord_clean.close()

        coord_p = AlnSinterCoordinator(poll_db)
        try:
            res = coord_p.process_stack_batch(
                list(self.ds.polluted_samples), "polluted", watermark_ms=WM, step_commit=True
            )
            self.assertGreater(res["overdue_count"], 0)
            state = coord_p.get_state_snapshot()
            self._assert_cells_match_reference(state["cells"])
            # The polluted result equals the clean mixed run numerically.
            for key in self.refs:
                a = clean_state["cells"][key]
                b = state["cells"][key]
                for tid in self.refs[key].mean_by_tier:
                    self.assertEqual(a["tiers"][tid]["mean_temp_c"], b["tiers"][tid]["mean_temp_c"])
                    self.assertEqual(
                        a["tiers"][tid]["temp_variance_c2"], b["tiers"][tid]["temp_variance_c2"]
                    )
                self.assertEqual(
                    a["press_state"]["press_setpoint_mpa"],
                    b["press_state"]["press_setpoint_mpa"],
                )
        finally:
            coord_p.close()

    def test_concurrent_out_of_order_restart_resume_matches_uninterrupted(self) -> None:
        good = list(self.ds.good_samples)
        rng = __import__("random").Random(99)
        shuffled = list(good)
        rng.shuffle(shuffled)
        chunk_count = 8
        chunks = [shuffled[i::chunk_count] for i in range(chunk_count)]
        chunks = [c for c in chunks if c]
        mid = len(chunks) // 2

        # Uninterrupted concurrent reference run.
        ref_db = os.path.join(self._tmp.name, "uninterrupted.db")
        c_ref = AlnSinterCoordinator(ref_db)
        try:
            with ThreadPoolExecutor(max_workers=5) as pool:
                futs = [
                    pool.submit(
                        c_ref.process_stack_batch,
                        list(chunk), f"cc-{i:03d}", f"C{i % 4}", WM, False,
                    )
                    for i, chunk in enumerate(chunks)
                ]
                for f in futs:
                    f.result()
            c_ref.flush_press_steps()
            ref_state = c_ref.get_cells_snapshot()
        finally:
            c_ref.close()

        # Interrupted run: half the chunks concurrently, then close (crash simulation),
        # reopen the same file DB, resume the rest concurrently, flush.
        rs_db = os.path.join(self._tmp.name, "restart.db")
        c1 = AlnSinterCoordinator(rs_db)
        try:
            with ThreadPoolExecutor(max_workers=5) as pool:
                futs = [
                    pool.submit(
                        c1.process_stack_batch,
                        list(chunk), f"rs-{i:03d}", f"C{i % 4}", WM, False,
                    )
                    for i, chunk in enumerate(chunks[:mid])
                ]
                for f in futs:
                    f.result()
        finally:
            c1.close()

        c2 = AlnSinterCoordinator(rs_db)
        try:
            with ThreadPoolExecutor(max_workers=5) as pool:
                futs = [
                    pool.submit(
                        c2.process_stack_batch,
                        list(chunk), f"rs-{i:03d}", f"C{i % 4}", WM, False,
                    )
                    for i, chunk in enumerate(chunks[mid:], start=mid)
                ]
                for f in futs:
                    f.result()
            c2.flush_press_steps()
            rs_state = c2.get_cells_snapshot()

            # Redelivering an already committed chunk after restart is idempotent.
            replay = c2.process_stack_batch(
                list(chunks[0]), "rs-000", "C0", WM, False
            )
            self.assertTrue(replay["idempotent_replay"])
            after_replay = c2.get_cells_snapshot()
            self.assertEqual(
                rs_state["checkpoint_digest"], after_replay["checkpoint_digest"]
            )
        finally:
            c2.close()

        for key in self.refs:
            a = ref_state["cells"][key]
            b = rs_state["cells"][key]
            for tid in self.refs[key].mean_by_tier:
                self.assertLess(
                    abs(a["tiers"][tid]["mean_temp_c"] - b["tiers"][tid]["mean_temp_c"]),
                    TOLERANCE,
                    f"restart delta {key} {tid}",
                )
                self.assertLess(
                    abs(a["tiers"][tid]["axial_delta_c"] - b["tiers"][tid]["axial_delta_c"]),
                    TOLERANCE,
                )
            self.assertLess(
                abs(a["press_state"]["press_setpoint_mpa"] - b["press_state"]["press_setpoint_mpa"]),
                TOLERANCE,
                f"restart press {key}",
            )
            # Both must also agree with the per-cell whole-batch reference.
            ref = self.refs[key]
            self.assertLess(
                abs(b["press_state"]["press_setpoint_mpa"] - ref.press_mpa), TOLERANCE
            )
            for tid, mean in ref.mean_by_tier.items():
                self.assertLess(
                    abs(b["tiers"][tid]["mean_temp_c"] - mean), TOLERANCE
                )

    def test_retract_mixed_bundle_restores_cell_state(self) -> None:
        coord = AlnSinterCoordinator(self.db)
        try:
            res = coord.process_stack_batch(
                list(self.ds.good_samples), "mixed-retract", watermark_ms=WM, step_commit=True
            )
            self.assertEqual(res["cell_count"], 6)
            before = coord.get_state_snapshot()
            self.assertGreater(before["total_active_count"], 0)
            out = coord.rollback_or_retract(action="retract", commit_key="mixed-retract")
            self.assertEqual(out["action"], "retract")
            self.assertEqual(len(out["retracted_cells"]), 6)
            after = coord.get_state_snapshot()
            self.assertEqual(after["total_active_count"], 0)
            self.assertEqual(out["total_active_count"], 0)
        finally:
            coord.close()

    def test_adaptive_split_submission_uses_derived_commit_keys(self) -> None:
        coord = AlnSinterCoordinator(self.db)
        try:
            payload_samples = [
                AxialProbeSample(
                    f"sp-{fi}-{si}-{i}", furnace, segment, f"T{i % 3 + 1:02d}", WM - i,
                    1850.0 + fi * 2 + si * 8, 1850.0, 30.0, 0.96, segment_id=segment,
                )
                for fi, furnace in enumerate(("HPF-01", "HPF-02"))
                for si, segment in enumerate(("HEAT", "SOAK"))
                for i in range(12)
            ]
            out = coord.submit_incoming(
                payload_samples, "root-split", watermark_ms=WM, force_split=True
            )
            self.assertTrue(out["split"])
            self.assertEqual(out["cell_count"], 4)
            self.assertEqual(len(out["sub_commits"]), 4)
            state = coord.get_state_snapshot()
            self.assertEqual(state["cell_count"], 4)
            # Replaying the root adaptive submission is fully idempotent.
            again = coord.submit_incoming(
                payload_samples, "root-split", watermark_ms=WM, force_split=True
            )
            self.assertTrue(again["idempotent_replay"])
            self.assertEqual(coord.get_state_snapshot()["total_active_count"], state["total_active_count"])
        finally:
            coord.close()


class TestHttpCellsAndScenarioCli(unittest.TestCase):
    def test_http_mixed_payload_is_cell_isolated_and_cells_route(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            coord = AlnSinterCoordinator(os.path.join(tmp, "http.db"))
            try:
                router = SinterHttpRouter(coord)
                st, body = router.dispatch(
                    "POST", "/api/v1/sinter/stacks", _mixed_payload("http-mix-1")
                )
                self.assertEqual(st, 200, body)
                self.assertFalse(body["idempotent_replay"])
                self.assertEqual(body["cell_count"], 4)
                # Overdue record excluded as late_overdue; pad + open masked.
                self.assertEqual(body["overdue_count"], 1)
                self.assertEqual(body["masked_count"], 3)  # pad, open, late
                self.assertEqual(body["active_count"], 8)

                st_cells, cells = router.dispatch("GET", "/api/v1/sinter/cells")
                self.assertEqual(st_cells, 200)
                self.assertEqual(cells["cell_count"], 4)
                keys = set(cells["cells"].keys())
                self.assertEqual(
                    keys,
                    {
                        "HPF-01\x1fHEAT", "HPF-01\x1fSOAK",
                        "HPF-02\x1fHEAT", "HPF-02\x1fSOAK",
                    },
                )
                # HPF-01/SOAK T01 mean must be 1849.4 (1850 - 0.6), untouched by the pad.
                t01 = cells["cells"]["HPF-01\x1fSOAK"]["tiers"]["T01"]
                self.assertAlmostEqual(t01["mean_temp_c"], 1849.4, places=10)
                # HPF-01/HEAT T01 mean must be 1819.4 despite the 1999 overdue record.
                t01_heat = cells["cells"]["HPF-01\x1fHEAT"]["tiers"]["T01"]
                self.assertAlmostEqual(t01_heat["mean_temp_c"], 1819.4, places=10)

                st_state, state = router.dispatch("GET", "/api/v1/sinter/state")
                self.assertEqual(st_state, 200)
                self.assertIn("cells", state)
                self.assertEqual(state["total_active_count"], 8)

                st_flush, flush = router.dispatch("POST", "/api/v1/sinter/flush", b"{}")
                self.assertEqual(st_flush, 200)
                self.assertEqual(len(flush["flushed_cells"]), 4)

                st_routes, routes = router.dispatch("GET", "/routes")
                paths = {r["path"] for r in routes["routes"]}
                self.assertIn("/api/v1/sinter/cells", paths)
                self.assertIn("/api/v1/sinter/flush", paths)

                # Idempotent replay over HTTP.
                st2, body2 = router.dispatch(
                    "POST", "/api/v1/sinter/stacks", _mixed_payload("http-mix-1")
                )
                self.assertEqual(st2, 200)
                self.assertTrue(body2["idempotent_replay"])
            finally:
                coord.close()

    def test_full_scenario_report_passes_all_axes(self) -> None:
        report = run_mixed_alignment_scenario(
            furnaces=("HPF-01", "HPF-02"),
            segments=("HEAT", "SOAK"),
            num_tiers=6,
            per_cell=18,
            seed=4242,
            chunk_count=6,
            workers=3,
            include_perf=False,
        )
        self.assertTrue(report.all_passed, report.to_dict())
        self.assertLessEqual(report.one_shot_max_delta, TOLERANCE)
        self.assertLessEqual(report.mask_invariance_max_delta, TOLERANCE)
        self.assertLessEqual(report.concurrent_max_delta, TOLERANCE)
        self.assertLessEqual(report.restart_max_delta, TOLERANCE)
        self.assertLessEqual(report.restart_vs_whole_max_delta, TOLERANCE)
        self.assertTrue(report.idempotent_resume_ok)
        self.assertEqual(report.cell_count, 4)

    def test_packing_benchmark_keeps_linear_memory_and_latency(self) -> None:
        metrics = run_packing_benchmark(items=120, num_cells=4, batches=4)
        self.assertTrue(metrics["linear_memory_ok"])
        self.assertTrue(metrics["latency_baseline_held"])
        self.assertTrue(metrics["throughput_baseline_held"])
        self.assertLessEqual(metrics["memory_growth_ratio"], 2.6)

    def test_cli_run_command_exits_zero_and_reports_pass(self) -> None:
        code, payload = run_cli(
            ["run", "--furnaces", "2", "--segments", "2", "--tiers", "6",
             "--per-cell", "16", "--chunks", "6", "--workers", "3", "--no-perf"]
        )
        self.assertEqual(code, 0, payload)
        assert payload is not None
        self.assertTrue(payload["all_passed"])
        self.assertLess(payload["restart_max_delta"], TOLERANCE)


class TestEmptyAndBoundaryPress(unittest.TestCase):
    def test_future_only_batch_keeps_legacy_press_state_shape(self) -> None:
        coord = AlnSinterCoordinator(":memory:")
        try:
            future = [
                AxialProbeSample(
                    "f1", "HPF-01", "S0", "T01", WM + 5000, 1900.0, 1850.0, 30.0, 0.96,
                )
            ]
            res = coord.process_stack_batch(future, "future-only", watermark_ms=WM, step_commit=True)
            self.assertEqual(res["active_count"], 0)
            self.assertEqual(res["future_quarantined"], 1)
            self.assertEqual(res["cell_count"], 0)
            self.assertIn("press_setpoint_mpa", res["press_state"])
            self.assertEqual(res["press_state"]["press_setpoint_mpa"], 30.0)
            state = coord.get_state_snapshot()
            self.assertEqual(state["total_active_count"], 0)
        finally:
            coord.close()

    def test_authoritative_epoch_step_matches_whole_batch_controller(self) -> None:
        from aln_sinter_align.furnace_ver_wal import SinterCurveVersion
        from aln_sinter_align.press_curve_step import PressCurveController
        from aln_sinter_align.sinter_tier_fold import AxialFoldEngine

        ds = generate_multi_furnace_dataset(
            furnaces=("HPF-01",), segments=("SOAK",), num_tiers=6,
            per_cell=24, seed=31, include_pollution=False,
        )
        coord_obj = ds.coordinates[0]
        samples = ds.cell_samples[coord_obj]
        ver = SinterCurveVersion(version_id="v1", curve_name="C")
        ing = RamStackIngestor().ingest(samples, watermark_ms=WM)
        records = ing.active_records + ing.masked_records

        # Reference: one whole delta through the classic accumulate + apply path.
        engine = AxialFoldEngine()
        delta = engine.fold_records_to_delta(records, "whole", ver.version_id, cell=coord_obj)
        engine.apply_delta(delta)
        classic = PressCurveController(ver)
        classic.accumulate_delta(delta, ver)
        classic_receipt = classic.apply_accumulated_step(ver)

        # Boundary path: finalized merged accumulators -> authoritative epoch step.
        boundary = PressCurveController(ver)
        receipt = boundary.apply_epoch_from_accumulators(ver, engine.snapshot_accumulators())
        self.assertLess(
            abs(receipt.press_setpoint_mpa - classic_receipt.press_setpoint_mpa), TOLERANCE
        )
        self.assertLess(abs(receipt.soak_trim_c - classic_receipt.soak_trim_c), TOLERANCE)


if __name__ == "__main__":
    unittest.main()
