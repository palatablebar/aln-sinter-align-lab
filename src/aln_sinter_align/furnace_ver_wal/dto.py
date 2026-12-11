"""Data contracts and exceptions for the SQLite WAL sintering curve version store."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from aln_sinter_align.sinter_tier_fold.dto import (
    CellBundleDelta,
    ShardFoldDelta,
    TierFoldAccumulator,
)


class OptimisticLockError(RuntimeError):
    """Raised when a version mutation fails expected_lock_rev optimistic verification."""


class CommitConflictError(RuntimeError):
    """Raised when an existing commit_key is replayed with a conflicting digest."""


class VersionNotFoundError(KeyError):
    """Raised when a requested sintering curve version or commit key does not exist."""


@dataclass(frozen=True, slots=True)
class SinterCurveVersion:
    """Authoritative sintering schedule parameters propagated to downstream modules."""

    version_id: str
    curve_name: str
    target_soak_c: float = 1850.0
    base_press_mpa: float = 30.0
    lr_step: float = 0.25
    grad_clip_norm: float = 2.5
    decay_rate: float = 0.96
    drift_scale_temp: float = 1.5
    drift_limit_z: float = 3.0
    is_active: bool = True
    lock_rev: int = 1
    created_at_ms: int = 0
    parent_version_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RamCommitRecord:
    """Ledger entry in ram_commits tracking an idempotent shard commit or retraction."""

    commit_key: str
    version_id: str
    shard_id: str
    watermark_ms: int
    active_count: int
    masked_count: int
    status: str
    payload_digest: str
    committed_at_ms: int


@dataclass(frozen=True, slots=True)
class TierCheckpointRow:
    """Persisted bounded checkpoint row in tier_checkpoints for one tier and version."""

    version_id: str
    tier_id: str
    lock_rev: int
    active_count: int
    mean_temp_c: float
    temp_var: float
    mean_ram_mpa: float
    step_count: int
    press_setpoint_mpa: float
    accumulator: TierFoldAccumulator
    is_isolated: bool = False


@dataclass(frozen=True, slots=True)
class CellCheckpointRow:
    """Persisted per ``(version_id, furnace, segment, tier)`` fold checkpoint."""

    version_id: str
    cell_key: str
    furnace_id: str
    segment_id: str
    tier_id: str
    lock_rev: int
    active_count: int
    masked_count: int
    mean_temp_c: float
    temp_var: float
    mean_ram_mpa: float
    accumulator: TierFoldAccumulator
    is_isolated: bool = False


@dataclass(frozen=True, slots=True)
class CellPressCheckpointRow:
    """Persisted per ``(version_id, cell)`` press epoch for restart recovery."""

    version_id: str
    cell_key: str
    furnace_id: str
    segment_id: str
    lock_rev: int
    step_count: int
    press_setpoint_mpa: float
    soak_trim_c: float
    pending_active_count: int
    pending_micro_batch_count: int
    sum_grad_press: tuple[float, float]
    sum_grad_soak: tuple[float, float]
    discarded_stale_buffers: int = 0


@dataclass(frozen=True, slots=True)
class CommitOutcome:
    """Result of an idempotent WAL shard commit."""

    commit_key: str
    version_id: str
    lock_rev: int
    idempotent_replay: bool
    status: str


@dataclass(frozen=True, slots=True)
class RollbackOutcome:
    """Result of an optimistic-locked curve version switch/rollback or retraction."""

    action: str
    active_version: SinterCurveVersion
    previous_version_id: str
    isolated_checkpoint_count: int
    retracted_delta: ShardFoldDelta | None = None
    retracted_bundle: CellBundleDelta | None = None
