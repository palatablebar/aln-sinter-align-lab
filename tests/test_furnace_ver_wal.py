"""Unit tests for furnace_ver_wal SQLite WAL locking, idempotency, retraction, and rollback."""

from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest

from aln_sinter_align.furnace_ver_wal import (
    CommitConflictError,
    FurnaceVersionWal,
    OptimisticLockError,
    SinterCurveVersion,
    VersionNotFoundError,
)
from aln_sinter_align.sinter_tier_fold import (
    ShardFoldDelta,
    TierFoldAccumulator,
    finalize_stack_summary,
)


def _sample_delta(version_id: str, shard_id: str = "S0", temp_anchor: float = 1850.0) -> ShardFoldDelta:
    acc = TierFoldAccumulator(
        tier_id="T01",
        active_count=2,
        masked_count=0,
        anchor_temp_c=temp_anchor,
        sum_dt=(1.0, 0.0),
        sum_dt2=(0.5, 0.0),
        sum_ref=(3700.0, 0.0),
        sum_ram=(60.0, 0.0),
        sum_density=(1.94, 0.0),
    )
    return ShardFoldDelta(
        shard_id=shard_id,
        version_id=version_id,
        active_count=2,
        masked_count=0,
        tier_deltas={"T01": acc},
    )


class TestFurnaceVersionWal(unittest.TestCase):
    def test_default_version_bootstrapped_and_tables_exist(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "furnace.db")
            wal = FurnaceVersionWal(db_path)
            try:
                active = wal.get_active_version()
                self.assertTrue(active.is_active)
                self.assertEqual(active.lock_rev, 1)
                conn = sqlite3.connect(db_path)
                try:
                    mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
                    tables = {
                        r[0]
                        for r in conn.execute(
                            "SELECT name FROM sqlite_master WHERE type='table'"
                        ).fetchall()
                    }
                finally:
                    conn.close()
                self.assertEqual(str(mode).lower(), "wal")
                self.assertTrue({"sinter_versions", "ram_commits", "tier_checkpoints"}.issubset(tables))
            finally:
                wal.close()

    def test_idempotent_commit_and_digest_conflict(self) -> None:
        wal = FurnaceVersionWal(":memory:")
        try:
            ver = wal.get_active_version()
            delta = _sample_delta(ver.version_id)
            summary = finalize_stack_summary(delta.tier_deltas)
            first = wal.commit_shard_idempotent(
                "ck-01", ver.version_id, "S0", 100_000, "digest-aaa",
                delta, delta.tier_deltas, summary.tier_results, 1, 30.2,
            )
            self.assertFalse(first.idempotent_replay)
            replay = wal.commit_shard_idempotent(
                "ck-01", ver.version_id, "S0", 100_000, "digest-aaa",
                delta, delta.tier_deltas, summary.tier_results, 1, 30.2,
            )
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(replay.lock_rev, first.lock_rev)
            with self.assertRaises(CommitConflictError):
                wal.commit_shard_idempotent(
                    "ck-01", ver.version_id, "S0", 100_000, "digest-bbb",
                    delta, delta.tier_deltas, summary.tier_results, 1, 30.2,
                )
        finally:
            wal.close()

    def test_optimistic_lock_and_version_rollback(self) -> None:
        wal = FurnaceVersionWal(":memory:")
        try:
            v1 = wal.get_active_version()
            v2 = wal.register_version(
                SinterCurveVersion(
                    version_id="v2-soak-1880",
                    curve_name="AlN-1880C",
                    target_soak_c=1880.0,
                    base_press_mpa=34.0,
                    parent_version_id=v1.version_id,
                ),
                activate=True,
                expected_lock_rev=v1.lock_rev,
            )
            delta = _sample_delta(v2.version_id, temp_anchor=1880.0)
            summary = finalize_stack_summary(delta.tier_deltas)
            c_out = wal.commit_shard_idempotent(
                "ck-v2", v2.version_id, "S0", 100_000, "dig-v2",
                delta, delta.tier_deltas, summary.tier_results, 1, 34.1,
            )
            with self.assertRaises(OptimisticLockError):
                wal.rollback_to_version(v1.version_id, expected_lock_rev=c_out.lock_rev - 1)

            rb = wal.rollback_to_version(v1.version_id, expected_lock_rev=c_out.lock_rev)
            self.assertEqual(rb.active_version.version_id, v1.version_id)
            self.assertEqual(rb.previous_version_id, v2.version_id)
            self.assertEqual(rb.isolated_checkpoint_count, 1)
            self.assertEqual(wal.load_checkpoints(v2.version_id), {})
        finally:
            wal.close()

    def test_retract_commit_returns_delta_and_blocks_double_retract(self) -> None:
        wal = FurnaceVersionWal(":memory:")
        try:
            ver = wal.get_active_version()
            delta = _sample_delta(ver.version_id, shard_id="S2")
            summary = finalize_stack_summary(delta.tier_deltas)
            wal.commit_shard_idempotent(
                "ck-ret", ver.version_id, "S2", 100_000, "dig-ret",
                delta, delta.tier_deltas, summary.tier_results, 1, 30.0,
            )
            res = wal.retract_commit("ck-ret")
            self.assertIsNotNone(res.retracted_delta)
            assert res.retracted_delta is not None
            self.assertEqual(res.retracted_delta.shard_id, "S2")
            with self.assertRaises(CommitConflictError):
                wal.retract_commit("ck-ret")
        finally:
            wal.close()

    def test_register_version_stale_lock_raises(self) -> None:
        wal = FurnaceVersionWal(":memory:")
        try:
            with self.assertRaises(OptimisticLockError):
                wal.register_version(
                    SinterCurveVersion(version_id="v-bad", curve_name="Bad"),
                    activate=True,
                    expected_lock_rev=99,
                )
        finally:
            wal.close()

    def test_unknown_version_and_commit_raise_not_found(self) -> None:
        wal = FurnaceVersionWal(":memory:")
        try:
            with self.assertRaises(VersionNotFoundError):
                wal.rollback_to_version("missing-v", expected_lock_rev=1)
            with self.assertRaises(VersionNotFoundError):
                wal.retract_commit("missing-commit")
        finally:
            wal.close()

    def test_checkpoint_load_and_list_commits_roundtrip(self) -> None:
        wal = FurnaceVersionWal(":memory:")
        try:
            ver = wal.get_active_version()
            delta = _sample_delta(ver.version_id)
            summary = finalize_stack_summary(delta.tier_deltas)
            wal.commit_shard_idempotent(
                "ck-rt", ver.version_id, "S0", 100_000, "dig-rt",
                delta, delta.tier_deltas, summary.tier_results, 2, 31.5,
            )
            ckpts = wal.load_checkpoints(ver.version_id)
            self.assertIn("T01", ckpts)
            self.assertEqual(ckpts["T01"].step_count, 2)
            self.assertAlmostEqual(ckpts["T01"].press_setpoint_mpa, 31.5, places=6)
            commits = wal.list_commits(ver.version_id)
            self.assertEqual(len(commits), 1)
            self.assertEqual(commits[0].commit_key, "ck-rt")
        finally:
            wal.close()


if __name__ == "__main__":
    unittest.main()
