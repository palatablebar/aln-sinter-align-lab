"""SQLite WAL persistence facade for curve versions, idempotent commits, and rollback."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from typing import Iterator, Mapping

from aln_sinter_align.furnace_ver_wal.dto import (
    CellCheckpointRow,
    CellPressCheckpointRow,
    CommitConflictError,
    CommitOutcome,
    OptimisticLockError,
    RamCommitRecord,
    RollbackOutcome,
    SinterCurveVersion,
    TierCheckpointRow,
    VersionNotFoundError,
)
from aln_sinter_align.sinter_tier_fold.dto import (
    CellBundleDelta,
    ShardFoldDelta,
    TierAggregateResult,
    TierFoldAccumulator,
)

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS sinter_versions ("
    "version_id TEXT PRIMARY KEY, curve_name TEXT NOT NULL, target_soak_c REAL NOT NULL, "
    "base_press_mpa REAL NOT NULL, lr_step REAL NOT NULL, grad_clip_norm REAL NOT NULL, "
    "decay_rate REAL NOT NULL, drift_scale_temp REAL NOT NULL, drift_limit_z REAL NOT NULL, "
    "is_active INTEGER NOT NULL DEFAULT 0, lock_rev INTEGER NOT NULL DEFAULT 1, "
    "created_at_ms INTEGER NOT NULL, parent_version_id TEXT);"
    "CREATE TABLE IF NOT EXISTS ram_commits ("
    "commit_key TEXT PRIMARY KEY, version_id TEXT NOT NULL, shard_id TEXT NOT NULL, "
    "watermark_ms INTEGER NOT NULL, active_count INTEGER NOT NULL, masked_count INTEGER NOT NULL, "
    "status TEXT NOT NULL, payload_digest TEXT NOT NULL, delta_json TEXT NOT NULL, "
    "committed_at_ms INTEGER NOT NULL, FOREIGN KEY(version_id) REFERENCES sinter_versions(version_id));"
    "CREATE TABLE IF NOT EXISTS tier_checkpoints ("
    "version_id TEXT NOT NULL, tier_id TEXT NOT NULL, lock_rev INTEGER NOT NULL, "
    "active_count INTEGER NOT NULL, mean_temp_c REAL NOT NULL, temp_var REAL NOT NULL, "
    "mean_ram_mpa REAL NOT NULL, step_count INTEGER NOT NULL, press_setpoint_mpa REAL NOT NULL, "
    "state_json TEXT NOT NULL, is_isolated INTEGER NOT NULL DEFAULT 0, updated_at_ms INTEGER NOT NULL, "
    "PRIMARY KEY(version_id, tier_id), FOREIGN KEY(version_id) REFERENCES sinter_versions(version_id));"
    "CREATE TABLE IF NOT EXISTS cell_checkpoints ("
    "version_id TEXT NOT NULL, cell_key TEXT NOT NULL, furnace_id TEXT NOT NULL, segment_id TEXT NOT NULL, "
    "tier_id TEXT NOT NULL, lock_rev INTEGER NOT NULL, active_count INTEGER NOT NULL, masked_count INTEGER NOT NULL, "
    "mean_temp_c REAL NOT NULL, temp_var REAL NOT NULL, mean_ram_mpa REAL NOT NULL, "
    "state_json TEXT NOT NULL, is_isolated INTEGER NOT NULL DEFAULT 0, updated_at_ms INTEGER NOT NULL, "
    "PRIMARY KEY(version_id, cell_key, tier_id), FOREIGN KEY(version_id) REFERENCES sinter_versions(version_id));"
    "CREATE TABLE IF NOT EXISTS cell_press_state ("
    "version_id TEXT NOT NULL, cell_key TEXT NOT NULL, furnace_id TEXT NOT NULL, segment_id TEXT NOT NULL, "
    "lock_rev INTEGER NOT NULL, step_count INTEGER NOT NULL, press_setpoint_mpa REAL NOT NULL, "
    "soak_trim_c REAL NOT NULL, pending_active_count INTEGER NOT NULL, pending_micro_batch_count INTEGER NOT NULL, "
    "sum_grad_press_json TEXT NOT NULL, sum_grad_soak_json TEXT NOT NULL, discarded_stale_buffers INTEGER NOT NULL DEFAULT 0, "
    "updated_at_ms INTEGER NOT NULL, "
    "PRIMARY KEY(version_id, cell_key), FOREIGN KEY(version_id) REFERENCES sinter_versions(version_id));"
)


_CELL_SEP = "\x1f"


def _split_cell_key(cell_key: str) -> tuple[str, str]:
    if _CELL_SEP in cell_key:
        furnace_id, segment_id = cell_key.split(_CELL_SEP, 1)
        return furnace_id, segment_id
    return "HPF-01", cell_key


class FurnaceVersionWal:
    """SQLite WAL store managing curve versions, optimistic locking, and checkpoints."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = NORMAL")
        self._conn.executescript(_SCHEMA_SQL)
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM sinter_versions").fetchone()
        if row is not None and int(row["cnt"]) == 0:
            self.register_version(
                SinterCurveVersion(
                    version_id="v1-soak-1850",
                    curve_name="AlN-Standard-1850C-30MPa",
                    created_at_ms=int(time.time() * 1000),
                ),
                activate=True,
            )

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def _immediate_tx(self) -> Iterator[None]:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def _row_to_version(self, row: sqlite3.Row) -> SinterCurveVersion:
        return SinterCurveVersion(
            str(row["version_id"]), str(row["curve_name"]), float(row["target_soak_c"]),
            float(row["base_press_mpa"]), float(row["lr_step"]), float(row["grad_clip_norm"]),
            float(row["decay_rate"]), float(row["drift_scale_temp"]), float(row["drift_limit_z"]),
            bool(row["is_active"]), int(row["lock_rev"]), int(row["created_at_ms"]),
            row["parent_version_id"],
        )

    def get_active_version(self) -> SinterCurveVersion:
        row = self._conn.execute("SELECT * FROM sinter_versions WHERE is_active = 1 LIMIT 1").fetchone()
        if row is None:
            raise VersionNotFoundError("no active sintering curve version found")
        return self._row_to_version(row)

    def list_versions(self) -> list[SinterCurveVersion]:
        rows = self._conn.execute("SELECT * FROM sinter_versions ORDER BY created_at_ms ASC, version_id ASC").fetchall()
        return [self._row_to_version(r) for r in rows]

    def register_version(
        self,
        version: SinterCurveVersion,
        activate: bool = False,
        expected_lock_rev: int | None = None,
    ) -> SinterCurveVersion:
        """Insert a new curve version and optionally activate it under BEGIN IMMEDIATE."""
        now_ms = version.created_at_ms or int(time.time() * 1000)
        with self._immediate_tx():
            current = self._conn.execute("SELECT lock_rev FROM sinter_versions WHERE is_active = 1 LIMIT 1").fetchone()
            next_rev = 1
            if current is not None:
                cur_rev = int(current["lock_rev"])
                if expected_lock_rev is not None and cur_rev != expected_lock_rev:
                    raise OptimisticLockError(f"expected lock_rev={expected_lock_rev}, actual={cur_rev}")
                next_rev = cur_rev + 1 if activate else cur_rev
            if activate:
                self._conn.execute("UPDATE sinter_versions SET is_active = 0 WHERE is_active = 1")
            self._conn.execute(
                "INSERT INTO sinter_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    version.version_id, version.curve_name, version.target_soak_c, version.base_press_mpa,
                    version.lr_step, version.grad_clip_norm, version.decay_rate, version.drift_scale_temp,
                    version.drift_limit_z, 1 if activate else 0, next_rev, now_ms, version.parent_version_id,
                ),
            )
        row = self._conn.execute("SELECT * FROM sinter_versions WHERE version_id = ?", (version.version_id,)).fetchone()
        return self._row_to_version(row)

    def _upsert_checkpoints(
        self,
        version_id: str,
        lock_rev: int,
        accumulators: Mapping[str, TierFoldAccumulator],
        tier_results: Mapping[str, TierAggregateResult],
        step_count: int,
        press_setpoint_mpa: float,
        now_ms: int,
    ) -> None:
        sql = (
            "INSERT INTO tier_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?) "
            "ON CONFLICT(version_id, tier_id) DO UPDATE SET lock_rev=excluded.lock_rev, "
            "active_count=excluded.active_count, mean_temp_c=excluded.mean_temp_c, "
            "temp_var=excluded.temp_var, mean_ram_mpa=excluded.mean_ram_mpa, "
            "step_count=excluded.step_count, press_setpoint_mpa=excluded.press_setpoint_mpa, "
            "state_json=excluded.state_json, is_isolated=0, updated_at_ms=excluded.updated_at_ms"
        )
        for tid, acc in sorted(accumulators.items()):
            res = tier_results[tid]
            self._conn.execute(
                sql,
                (
                    version_id, tid, lock_rev, res.active_count, res.mean_temp_c, res.temp_variance_c2,
                    res.mean_ram_mpa, step_count, press_setpoint_mpa, json.dumps(acc.to_dict(), sort_keys=True), now_ms,
                ),
            )

    def commit_shard_idempotent(
        self,
        commit_key: str,
        version_id: str,
        shard_id: str,
        watermark_ms: int,
        payload_digest: str,
        delta: ShardFoldDelta,
        accumulators: Mapping[str, TierFoldAccumulator],
        tier_results: Mapping[str, TierAggregateResult],
        step_count: int,
        press_setpoint_mpa: float,
    ) -> CommitOutcome:
        """Atomically persist shard commit and checkpoints with commit_key idempotency."""
        now_ms = int(time.time() * 1000)
        with self._immediate_tx():
            ver_row = self._conn.execute("SELECT lock_rev FROM sinter_versions WHERE version_id = ?", (version_id,)).fetchone()
            if ver_row is None:
                raise VersionNotFoundError(f"unknown version_id: {version_id}")
            existing = self._conn.execute("SELECT payload_digest, status, version_id FROM ram_commits WHERE commit_key = ?", (commit_key,)).fetchone()
            if existing is not None:
                if str(existing["payload_digest"]) != payload_digest:
                    raise CommitConflictError(f"commit_key={commit_key} digest mismatch on replay")
                return CommitOutcome(commit_key, str(existing["version_id"]), int(ver_row["lock_rev"]), True, str(existing["status"]))

            next_rev = int(ver_row["lock_rev"]) + 1
            self._conn.execute("UPDATE sinter_versions SET lock_rev = ? WHERE version_id = ?", (next_rev, version_id))
            self._conn.execute(
                "INSERT INTO ram_commits VALUES (?, ?, ?, ?, ?, ?, 'COMMITTED', ?, ?, ?)",
                (
                    commit_key, version_id, shard_id, watermark_ms, delta.active_count, delta.masked_count,
                    payload_digest, json.dumps(delta.to_dict(), sort_keys=True), now_ms,
                ),
            )
            self._upsert_checkpoints(version_id, next_rev, accumulators, tier_results, step_count, press_setpoint_mpa, now_ms)
            return CommitOutcome(commit_key, version_id, next_rev, False, "COMMITTED")

    def retract_commit(self, commit_key: str, expected_lock_rev: int | None = None) -> RollbackOutcome:
        """Mark a committed shard as RETRACTED and return its stored reversible delta."""
        with self._immediate_tx():
            active_ver = self._conn.execute("SELECT version_id, lock_rev FROM sinter_versions WHERE is_active = 1 LIMIT 1").fetchone()
            if active_ver is None:
                raise VersionNotFoundError("no active version")
            cur_rev = int(active_ver["lock_rev"])
            if expected_lock_rev is not None and cur_rev != expected_lock_rev:
                raise OptimisticLockError(f"retract expected lock_rev={expected_lock_rev}, actual={cur_rev}")
            commit_row = self._conn.execute("SELECT status, delta_json FROM ram_commits WHERE commit_key = ?", (commit_key,)).fetchone()
            if commit_row is None:
                raise VersionNotFoundError(f"unknown commit_key: {commit_key}")
            if str(commit_row["status"]) == "RETRACTED":
                raise CommitConflictError(f"commit_key={commit_key} already retracted")
            self._conn.execute("UPDATE ram_commits SET status = 'RETRACTED' WHERE commit_key = ?", (commit_key,))
            self._conn.execute("UPDATE sinter_versions SET lock_rev = ? WHERE version_id = ?", (cur_rev + 1, str(active_ver["version_id"])))
            delta = ShardFoldDelta.from_dict(json.loads(str(commit_row["delta_json"])))
        updated = self.get_active_version()
        return RollbackOutcome("retract", updated, updated.version_id, 0, delta)

    def persist_checkpoints(
        self,
        version_id: str,
        accumulators: Mapping[str, TierFoldAccumulator],
        tier_results: Mapping[str, TierAggregateResult],
        step_count: int,
        press_setpoint_mpa: float,
    ) -> int:
        """Persist updated checkpoint rows after a retraction or replay."""
        now_ms = int(time.time() * 1000)
        with self._immediate_tx():
            ver_row = self._conn.execute("SELECT lock_rev FROM sinter_versions WHERE version_id = ?", (version_id,)).fetchone()
            if ver_row is None:
                raise VersionNotFoundError(f"unknown version_id: {version_id}")
            lock_rev = int(ver_row["lock_rev"])
            self._upsert_checkpoints(version_id, lock_rev, accumulators, tier_results, step_count, press_setpoint_mpa, now_ms)
            return lock_rev

    def get_commit(self, commit_key: str) -> RamCommitRecord | None:
        """Return a ledger row by commit key, or ``None`` when unknown."""
        row = self._conn.execute(
            "SELECT * FROM ram_commits WHERE commit_key = ?", (commit_key,)
        ).fetchone()
        if row is None:
            return None
        return RamCommitRecord(
            str(row["commit_key"]), str(row["version_id"]), str(row["shard_id"]),
            int(row["watermark_ms"]),
            int(row["active_count"]), int(row["masked_count"]), str(row["status"]),
            str(row["payload_digest"]), int(row["committed_at_ms"]),
        )

    def _upsert_cell_checkpoints(
        self,
        version_id: str,
        lock_rev: int,
        cell_snapshots: Mapping[str, Mapping[str, TierFoldAccumulator]],
        cell_results: Mapping[str, Mapping[str, TierAggregateResult]],
        now_ms: int,
    ) -> None:
        sql = (
            "INSERT INTO cell_checkpoints ("
            "version_id, cell_key, furnace_id, segment_id, tier_id, lock_rev, "
            "active_count, masked_count, mean_temp_c, temp_var, mean_ram_mpa, "
            "state_json, is_isolated, updated_at_ms) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?) "
            "ON CONFLICT(version_id, cell_key, tier_id) DO UPDATE SET lock_rev=excluded.lock_rev, "
            "active_count=excluded.active_count, masked_count=excluded.masked_count, "
            "mean_temp_c=excluded.mean_temp_c, temp_var=excluded.temp_var, "
            "mean_ram_mpa=excluded.mean_ram_mpa, state_json=excluded.state_json, "
            "is_isolated=0, updated_at_ms=excluded.updated_at_ms"
        )
        for cell_key, tiers in sorted(cell_snapshots.items()):
            furnace_id, segment_id = _split_cell_key(cell_key)
            for tid, acc in sorted(tiers.items()):
                res = cell_results[cell_key][tid]
                self._conn.execute(
                    sql,
                    (
                        version_id, cell_key, furnace_id, segment_id,
                        tid, lock_rev, res.active_count, res.masked_count, res.mean_temp_c,
                        res.temp_variance_c2, res.mean_ram_mpa,
                        json.dumps(acc.to_dict(), sort_keys=True), now_ms,
                    ),
                )

    def _upsert_cell_press_states(
        self,
        version_id: str,
        lock_rev: int,
        press_epochs: Mapping[str, object],
        now_ms: int,
    ) -> None:
        sql = (
            "INSERT INTO cell_press_state ("
            "version_id, cell_key, furnace_id, segment_id, lock_rev, step_count, "
            "press_setpoint_mpa, soak_trim_c, pending_active_count, pending_micro_batch_count, "
            "sum_grad_press_json, sum_grad_soak_json, discarded_stale_buffers, updated_at_ms) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(version_id, cell_key) DO UPDATE SET lock_rev=excluded.lock_rev, "
            "step_count=excluded.step_count, press_setpoint_mpa=excluded.press_setpoint_mpa, "
            "soak_trim_c=excluded.soak_trim_c, pending_active_count=excluded.pending_active_count, "
            "pending_micro_batch_count=excluded.pending_micro_batch_count, "
            "sum_grad_press_json=excluded.sum_grad_press_json, "
            "sum_grad_soak_json=excluded.sum_grad_soak_json, "
            "discarded_stale_buffers=excluded.discarded_stale_buffers, updated_at_ms=excluded.updated_at_ms"
        )
        for cell_key, epoch in sorted(press_epochs.items()):
            d = epoch.to_dict() if hasattr(epoch, "to_dict") else dict(epoch)
            furnace_id, segment_id = _split_cell_key(cell_key)
            self._conn.execute(
                sql,
                (
                    version_id, cell_key, furnace_id, segment_id,
                    lock_rev, int(d["step_count"]), float(d["press_setpoint_mpa"]),
                    float(d["soak_trim_c"]), int(d["pending_active_count"]),
                    int(d.get("pending_micro_batch_count", 0)),
                    json.dumps(d["sum_grad_press"], sort_keys=True),
                    json.dumps(d["sum_grad_soak"], sort_keys=True),
                    int(d.get("discarded_stale_buffers", 0)), now_ms,
                ),
            )

    def commit_cell_bundle(
        self,
        commit_key: str,
        version_id: str,
        shard_id: str,
        watermark_ms: int,
        payload_digest: str,
        bundle: CellBundleDelta,
        cell_snapshots: Mapping[str, Mapping[str, TierFoldAccumulator]],
        cell_results: Mapping[str, Mapping[str, TierAggregateResult]],
        press_epochs: Mapping[str, object],
    ) -> CommitOutcome:
        """Atomically persist a multi-cell bundle commit plus all cell checkpoints."""
        now_ms = int(time.time() * 1000)
        with self._immediate_tx():
            ver_row = self._conn.execute(
                "SELECT lock_rev FROM sinter_versions WHERE version_id = ?", (version_id,)
            ).fetchone()
            if ver_row is None:
                raise VersionNotFoundError(f"unknown version_id: {version_id}")
            existing = self._conn.execute(
                "SELECT payload_digest, status, version_id FROM ram_commits WHERE commit_key = ?",
                (commit_key,),
            ).fetchone()
            if existing is not None:
                if str(existing["payload_digest"]) != payload_digest:
                    raise CommitConflictError(
                        f"commit_key={commit_key} digest mismatch on replay"
                    )
                return CommitOutcome(
                    commit_key, str(existing["version_id"]), int(ver_row["lock_rev"]),
                    True, str(existing["status"]),
                )

            next_rev = int(ver_row["lock_rev"]) + 1
            self._conn.execute(
                "UPDATE sinter_versions SET lock_rev = ? WHERE version_id = ?",
                (next_rev, version_id),
            )
            self._conn.execute(
                "INSERT INTO ram_commits VALUES (?, ?, ?, ?, ?, ?, 'COMMITTED', ?, ?, ?)",
                (
                    commit_key, version_id, shard_id, watermark_ms,
                    bundle.active_count, bundle.masked_count, payload_digest,
                    json.dumps(bundle.to_dict(), sort_keys=True), now_ms,
                ),
            )
            self._upsert_cell_checkpoints(
                version_id, next_rev, cell_snapshots, cell_results, now_ms
            )
            self._upsert_cell_press_states(version_id, next_rev, press_epochs, now_ms)
            return CommitOutcome(commit_key, version_id, next_rev, False, "COMMITTED")

    def retract_cell_commit(
        self,
        commit_key: str,
        expected_lock_rev: int | None = None,
    ) -> RollbackOutcome:
        """Mark a cell-bundle commit RETRACTED and return its stored bundle."""
        with self._immediate_tx():
            active_ver = self._conn.execute(
                "SELECT version_id, lock_rev FROM sinter_versions WHERE is_active = 1 LIMIT 1"
            ).fetchone()
            if active_ver is None:
                raise VersionNotFoundError("no active version")
            cur_rev = int(active_ver["lock_rev"])
            if expected_lock_rev is not None and cur_rev != expected_lock_rev:
                raise OptimisticLockError(
                    f"retract expected lock_rev={expected_lock_rev}, actual={cur_rev}"
                )
            commit_row = self._conn.execute(
                "SELECT status, delta_json FROM ram_commits WHERE commit_key = ?", (commit_key,)
            ).fetchone()
            if commit_row is None:
                raise VersionNotFoundError(f"unknown commit_key: {commit_key}")
            if str(commit_row["status"]) == "RETRACTED":
                raise CommitConflictError(f"commit_key={commit_key} already retracted")
            self._conn.execute(
                "UPDATE ram_commits SET status = 'RETRACTED' WHERE commit_key = ?", (commit_key,)
            )
            self._conn.execute(
                "UPDATE sinter_versions SET lock_rev = ? WHERE version_id = ?",
                (cur_rev + 1, str(active_ver["version_id"])),
            )
            bundle = CellBundleDelta.from_dict(json.loads(str(commit_row["delta_json"])))
        updated = self.get_active_version()
        return RollbackOutcome(
            "retract", updated, updated.version_id, 0, None, bundle
        )

    def persist_cell_state(
        self,
        version_id: str,
        cell_snapshots: Mapping[str, Mapping[str, TierFoldAccumulator]],
        cell_results: Mapping[str, Mapping[str, TierAggregateResult]],
        press_epochs: Mapping[str, object] | None = None,
    ) -> int:
        """Persist cell fold checkpoints and optional press epochs after mutation."""
        now_ms = int(time.time() * 1000)
        with self._immediate_tx():
            ver_row = self._conn.execute(
                "SELECT lock_rev FROM sinter_versions WHERE version_id = ?", (version_id,)
            ).fetchone()
            if ver_row is None:
                raise VersionNotFoundError(f"unknown version_id: {version_id}")
            lock_rev = int(ver_row["lock_rev"])
            self._upsert_cell_checkpoints(
                version_id, lock_rev, cell_snapshots, cell_results, now_ms
            )
            if press_epochs is not None:
                self._upsert_cell_press_states(version_id, lock_rev, press_epochs, now_ms)
            return lock_rev

    def load_cell_checkpoints(
        self, version_id: str
    ) -> dict[str, dict[str, CellCheckpointRow]]:
        rows = self._conn.execute(
            "SELECT * FROM cell_checkpoints WHERE version_id = ? AND is_isolated = 0 "
            "ORDER BY cell_key ASC, tier_id ASC",
            (version_id,),
        ).fetchall()
        grouped: dict[str, dict[str, CellCheckpointRow]] = {}
        for r in rows:
            cell_key = str(r["cell_key"])
            grouped.setdefault(cell_key, {})[str(r["tier_id"])] = CellCheckpointRow(
                str(r["version_id"]), cell_key, str(r["furnace_id"]), str(r["segment_id"]),
                str(r["tier_id"]), int(r["lock_rev"]), int(r["active_count"]),
                int(r["masked_count"]), float(r["mean_temp_c"]), float(r["temp_var"]),
                float(r["mean_ram_mpa"]),
                TierFoldAccumulator.from_dict(json.loads(str(r["state_json"]))),
                bool(r["is_isolated"]),
            )
        return grouped

    def load_cell_press_states(self, version_id: str) -> dict[str, CellPressCheckpointRow]:
        rows = self._conn.execute(
            "SELECT * FROM cell_press_state WHERE version_id = ? ORDER BY cell_key ASC",
            (version_id,),
        ).fetchall()
        result: dict[str, CellPressCheckpointRow] = {}
        for r in rows:
            result[str(r["cell_key"])] = CellPressCheckpointRow(
                str(r["version_id"]), str(r["cell_key"]), str(r["furnace_id"]),
                str(r["segment_id"]), int(r["lock_rev"]), int(r["step_count"]),
                float(r["press_setpoint_mpa"]), float(r["soak_trim_c"]),
                int(r["pending_active_count"]), int(r["pending_micro_batch_count"]),
                tuple(json.loads(str(r["sum_grad_press_json"]))),  # type: ignore[arg-type]
                tuple(json.loads(str(r["sum_grad_soak_json"]))),  # type: ignore[arg-type]
                int(r["discarded_stale_buffers"]),
            )
        return result

    def rollback_to_version(self, target_version_id: str, expected_lock_rev: int) -> RollbackOutcome:
        """Switch active curve version with optimistic lock and isolate stale checkpoints."""
        with self._immediate_tx():
            current = self._conn.execute("SELECT version_id, lock_rev FROM sinter_versions WHERE is_active = 1 LIMIT 1").fetchone()
            if current is None:
                raise VersionNotFoundError("no active version to roll back from")
            cur_rev = int(current["lock_rev"])
            if cur_rev != expected_lock_rev:
                raise OptimisticLockError(f"rollback expected lock_rev={expected_lock_rev}, actual={cur_rev}")
            if self._conn.execute("SELECT 1 FROM sinter_versions WHERE version_id = ?", (target_version_id,)).fetchone() is None:
                raise VersionNotFoundError(f"unknown target_version_id: {target_version_id}")
            prev_vid = str(current["version_id"])
            isolated_count = int(self._conn.execute("UPDATE tier_checkpoints SET is_isolated = 1 WHERE version_id = ?", (prev_vid,)).rowcount)
            self._conn.execute("UPDATE cell_checkpoints SET is_isolated = 1 WHERE version_id = ?", (prev_vid,))
            self._conn.execute("UPDATE sinter_versions SET is_active = 0 WHERE is_active = 1")
            self._conn.execute("UPDATE sinter_versions SET is_active = 1, lock_rev = ? WHERE version_id = ?", (cur_rev + 1, target_version_id))
            self._conn.execute("UPDATE tier_checkpoints SET is_isolated = 0 WHERE version_id = ?", (target_version_id,))
            self._conn.execute("UPDATE cell_checkpoints SET is_isolated = 0 WHERE version_id = ?", (target_version_id,))
        return RollbackOutcome("rollback", self.get_active_version(), prev_vid, isolated_count)

    def load_checkpoints(self, version_id: str) -> dict[str, TierCheckpointRow]:
        rows = self._conn.execute(
            "SELECT * FROM tier_checkpoints WHERE version_id = ? AND is_isolated = 0 ORDER BY tier_id ASC",
            (version_id,),
        ).fetchall()
        return {
            str(r["tier_id"]): TierCheckpointRow(
                str(r["version_id"]), str(r["tier_id"]), int(r["lock_rev"]), int(r["active_count"]),
                float(r["mean_temp_c"]), float(r["temp_var"]), float(r["mean_ram_mpa"]),
                int(r["step_count"]), float(r["press_setpoint_mpa"]),
                TierFoldAccumulator.from_dict(json.loads(str(r["state_json"]))), bool(r["is_isolated"]),
            )
            for r in rows
        }

    def list_commits(self, version_id: str | None = None) -> list[RamCommitRecord]:
        sql = "SELECT * FROM ram_commits ORDER BY committed_at_ms ASC, commit_key ASC"
        params: tuple[object, ...] = ()
        if version_id is not None:
            sql = "SELECT * FROM ram_commits WHERE version_id = ? ORDER BY committed_at_ms ASC, commit_key ASC"
            params = (version_id,)
        return [
            RamCommitRecord(
                str(r["commit_key"]), str(r["version_id"]), str(r["shard_id"]), int(r["watermark_ms"]),
                int(r["active_count"]), int(r["masked_count"]), str(r["status"]),
                str(r["payload_digest"]), int(r["committed_at_ms"]),
            )
            for r in self._conn.execute(sql, params).fetchall()
        ]
