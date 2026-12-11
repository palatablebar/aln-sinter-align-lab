"""Top-level pipeline coordinator wiring all seven domain subpackages."""

from __future__ import annotations

import threading
from typing import Any, Sequence

from aln_sinter_align.axial_delta_norm.facade import AxialNormalizer
from aln_sinter_align.furnace_ver_wal.dto import SinterCurveVersion
from aln_sinter_align.furnace_ver_wal.facade import FurnaceVersionWal
from aln_sinter_align.grain_drift_fence.facade import GrainDriftMonitor
from aln_sinter_align.press_curve_step.facade import PressCurveController
from aln_sinter_align.ram_stack_ingest.dto import AxialProbeSample
from aln_sinter_align.ram_stack_ingest.facade import RamStackIngestor, parse_raw_samples
from aln_sinter_align.sinter_parity_bench.facade import (
    SinterParityBench,
    generate_synthetic_sinter_samples,
)
from aln_sinter_align.sinter_tier_fold.facade import (
    AxialFoldEngine,
    finalize_stack_summary,
    merge_tier_accumulators,
)


class AlnSinterCoordinator:
    """Thread-safe orchestrator propagating curve versions across ingest, fold, step, and drift."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._lock = threading.RLock()
        self._wal = FurnaceVersionWal(db_path=db_path)
        self._ingestor = RamStackIngestor()
        self._normalizer = AxialNormalizer()
        self._fold = AxialFoldEngine()
        self._bench = SinterParityBench()

        active_ver = self._wal.get_active_version()
        self._press = PressCurveController(active_ver)
        self._drift = GrainDriftMonitor(active_ver)
        self._last_watermark_ms = 0
        self._total_future_quarantined = 0
        self._reload_version_state(active_ver)

    def close(self) -> None:
        with self._lock:
            self._wal.close()

    def _reload_version_state(self, version: SinterCurveVersion) -> None:
        ckpts = self._wal.load_checkpoints(version.version_id)
        self._fold.load_accumulators({k: v.accumulator for k, v in ckpts.items()})
        restore_step = max((v.step_count for v in ckpts.values()), default=0)
        restore_press = (
            next(iter(ckpts.values())).press_setpoint_mpa if ckpts else version.base_press_mpa
        )
        self._press.sync_version(
            version,
            restore_step_count=restore_step,
            restore_press_mpa=restore_press,
        )
        self._drift.sync_version(version)
        if ckpts:
            self._drift.evaluate_stack(self._fold.summarize(), version)

    def process_stack_batch(
        self,
        samples: Sequence[AxialProbeSample | dict[str, Any]],
        commit_key: str,
        shard_id: str = "S0",
        watermark_ms: int | None = None,
        step_commit: bool = True,
    ) -> dict[str, Any]:
        """Ingest, normalize, fold, persist idempotently to WAL, and update press/drift state."""
        if not commit_key or not str(commit_key).strip():
            raise ValueError("commit_key must be non-empty")
        parsed: list[AxialProbeSample] = []
        raw_dicts: list[dict[str, Any]] = []
        for item in samples:
            if isinstance(item, AxialProbeSample):
                parsed.append(item)
            else:
                raw_dicts.append(item)
        if raw_dicts:
            parsed.extend(parse_raw_samples(raw_dicts))

        with self._lock:
            version = self._wal.get_active_version()
            ing = self._ingestor.ingest(parsed, watermark_ms=watermark_ms)
            all_recs = ing.active_records + ing.masked_records
            norm = self._normalizer.normalize_records(all_recs)
            delta = self._fold.fold_records_to_delta(
                all_recs, shard_id=shard_id, version_id=version.version_id
            )

            provisional = self._fold.snapshot_accumulators()
            for tid, t_delta in delta.tier_deltas.items():
                provisional[tid] = (
                    merge_tier_accumulators(provisional[tid], t_delta)
                    if tid in provisional
                    else t_delta
                )
            prov_summary = finalize_stack_summary(provisional)
            prov_drift = self._drift.evaluate_stack(prov_summary, version)

            press_state_before = self._press.state()
            next_step_est = press_state_before.step_count + (1 if step_commit and ing.active_count > 0 else 0)
            outcome = self._wal.commit_shard_idempotent(
                commit_key=commit_key,
                version_id=version.version_id,
                shard_id=shard_id,
                watermark_ms=ing.watermark_ms,
                payload_digest=ing.batch_digest,
                delta=delta,
                accumulators=provisional,
                tier_results=prov_summary.tier_results,
                step_count=next_step_est,
                press_setpoint_mpa=press_state_before.press_setpoint_mpa,
            )

            if outcome.idempotent_replay:
                cur_summary = self._fold.summarize()
                cur_drift = self._drift.evaluate_stack(cur_summary, version)
                return {
                    "commit_key": commit_key,
                    "idempotent_replay": True,
                    "active_version": version.version_id,
                    "lock_rev": outcome.lock_rev,
                    "watermark_ms": ing.watermark_ms,
                    "active_count": ing.active_count,
                    "masked_count": ing.masked_count,
                    "future_quarantined": ing.future_count,
                    "zero_variance_tiers": list(norm.zero_variance_tiers),
                    "isolated_tiers": list(cur_drift.isolated_tiers),
                    "press_state": self._press.state().to_dict(),
                    "checkpoint_digest": cur_summary.canonical_digest,
                }

            summary = self._fold.apply_delta(delta)
            drift_rep = self._drift.evaluate_stack(summary, version)
            self._press.accumulate_delta(
                delta,
                version,
                excluded_tiers=frozenset(drift_rep.isolated_tiers),
            )
            step_receipt = (
                self._press.apply_accumulated_step(version) if step_commit else None
            )
            p_state = self._press.state()
            self._wal.persist_checkpoints(
                version.version_id,
                self._fold.snapshot_accumulators(),
                summary.tier_results,
                p_state.step_count,
                p_state.press_setpoint_mpa,
            )
            self._last_watermark_ms = max(self._last_watermark_ms, ing.watermark_ms)
            self._total_future_quarantined += ing.future_count
            return {
                "commit_key": commit_key,
                "idempotent_replay": False,
                "active_version": version.version_id,
                "lock_rev": outcome.lock_rev,
                "watermark_ms": ing.watermark_ms,
                "active_count": ing.active_count,
                "masked_count": ing.masked_count,
                "future_quarantined": ing.future_count,
                "late_count": ing.late_count,
                "zero_variance_tiers": list(norm.zero_variance_tiers),
                "isolated_tiers": list(drift_rep.isolated_tiers),
                "stack_axial_span_c": summary.stack_axial_span_c,
                "press_state": p_state.to_dict(),
                "step_receipt": step_receipt.to_dict() if step_receipt else None,
                "checkpoint_digest": summary.canonical_digest,
            }

    def register_curve_version(
        self,
        version: SinterCurveVersion,
        activate: bool = True,
        expected_lock_rev: int | None = None,
    ) -> dict[str, Any]:
        """Register a curve version in WAL and propagate active parameters downstream."""
        with self._lock:
            saved = self._wal.register_version(
                version, activate=activate, expected_lock_rev=expected_lock_rev
            )
            if saved.is_active:
                self._reload_version_state(saved)
            return saved.to_dict()

    def rollback_or_retract(
        self,
        action: str,
        target_version_id: str | None = None,
        commit_key: str | None = None,
        expected_lock_rev: int | None = None,
    ) -> dict[str, Any]:
        """Execute optimistic-locked version rollback or reversible late-shard retraction."""
        with self._lock:
            if action == "rollback":
                if not target_version_id:
                    raise ValueError("target_version_id is required for rollback")
                cur = self._wal.get_active_version()
                exp_rev = cur.lock_rev if expected_lock_rev is None else int(expected_lock_rev)
                res = self._wal.rollback_to_version(target_version_id, expected_lock_rev=exp_rev)
                self._reload_version_state(res.active_version)
                return {
                    "action": "rollback",
                    "previous_version_id": res.previous_version_id,
                    "active_version": res.active_version.to_dict(),
                    "isolated_checkpoint_count": res.isolated_checkpoint_count,
                    "press_state": self._press.state().to_dict(),
                    "drift_epoch": self._drift.epoch_id,
                }
            if action == "retract":
                if not commit_key:
                    raise ValueError("commit_key is required for retract")
                res = self._wal.retract_commit(commit_key, expected_lock_rev=expected_lock_rev)
                assert res.retracted_delta is not None
                summary = self._fold.retract_delta(res.retracted_delta)
                drift_rep = self._drift.evaluate_stack(summary, res.active_version)
                p_state = self._press.state()
                self._wal.persist_checkpoints(
                    res.active_version.version_id,
                    self._fold.snapshot_accumulators(),
                    summary.tier_results,
                    p_state.step_count,
                    p_state.press_setpoint_mpa,
                )
                return {
                    "action": "retract",
                    "commit_key": commit_key,
                    "active_version": res.active_version.version_id,
                    "lock_rev": res.active_version.lock_rev,
                    "isolated_tiers": list(drift_rep.isolated_tiers),
                    "checkpoint_digest": summary.canonical_digest,
                    "total_active_count": summary.total_active_count,
                }
            raise ValueError(f"unsupported rollback action: {action}")

    def get_state_snapshot(self) -> dict[str, Any]:
        """Return active curve version, tier checkpoints, press setpoint, and drift report."""
        with self._lock:
            version = self._wal.get_active_version()
            summary = self._fold.summarize()
            drift_rep = self._drift.evaluate_stack(summary, version)
            return {
                "active_version": version.to_dict(),
                "watermark_ms": self._last_watermark_ms,
                "total_active_count": summary.total_active_count,
                "total_masked_count": summary.total_masked_count,
                "total_future_quarantined": self._total_future_quarantined,
                "stack_axial_span_c": summary.stack_axial_span_c,
                "stack_mean_temp_c": summary.stack_mean_temp_c,
                "checkpoint_digest": summary.canonical_digest,
                "press_state": self._press.state().to_dict(),
                "isolated_tiers": list(drift_rep.isolated_tiers),
                "tier_weights": drift_rep.tier_weights,
                "tiers": {k: v.to_dict() for k, v in sorted(summary.tier_results.items())},
            }

    def get_audit_report(self) -> dict[str, Any]:
        """Return WAL commit/retraction audit summary plus synthetic parity health check."""
        with self._lock:
            version = self._wal.get_active_version()
            commits = self._wal.list_commits()
            committed = sum(1 for c in commits if c.status == "COMMITTED")
            retracted = sum(1 for c in commits if c.status == "RETRACTED")
            wm = self._last_watermark_ms or 1_700_000_100_000
            probe_set = generate_synthetic_sinter_samples(num_items=72, watermark_ms=wm, seed=9915)
            parity = self._bench.verify_five_mode_parity(probe_set, watermark_ms=wm, version=version)
            return {
                "active_version": version.version_id,
                "lock_rev": version.lock_rev,
                "version_count": len(self._wal.list_versions()),
                "committed_batches": committed,
                "retracted_batches": retracted,
                "watermark_ms": self._last_watermark_ms,
                "parity_audit": parity.to_dict(),
            }

    def run_demo_pipeline(self) -> dict[str, Any]:
        """Execute a full synthetic multi-shard AlN sintering demo and parity verification."""
        wm = 1_700_000_100_000
        samples = generate_synthetic_sinter_samples(
            num_items=144,
            num_tiers=6,
            num_shards=4,
            watermark_ms=wm,
            outlier_tier="T06",
            seed=9915,
        )
        shards = self._ingestor.partition_by_shard(samples)
        last_res: dict[str, Any] = {}
        for idx, (sid, chunk) in enumerate(shards.items()):
            last_res = self.process_stack_batch(
                samples=chunk,
                commit_key=f"demo-{sid}",
                shard_id=sid,
                watermark_ms=wm,
                step_commit=(idx == len(shards) - 1),
            )
        state = self.get_state_snapshot()
        parity = self._bench.verify_five_mode_parity(
            samples, watermark_ms=wm, version=self._wal.get_active_version()
        )
        return {
            "active_version": state["active_version"]["version_id"],
            "lock_rev": state["active_version"]["lock_rev"],
            "watermark_ms": state["watermark_ms"],
            "active_count": state["total_active_count"],
            "masked_count": state["total_masked_count"],
            "future_quarantined": state["total_future_quarantined"],
            "isolated_tiers": state["isolated_tiers"],
            "press_setpoint_mpa": state["press_state"]["press_setpoint_mpa"],
            "checkpoint_digest": state["checkpoint_digest"],
            "parity_max_delta": max(
                parity.max_temp_delta,
                parity.max_var_delta,
                parity.max_press_delta,
                parity.max_weight_delta,
            ),
            "parity_passed": parity.passed,
            "last_commit_key": last_res.get("commit_key"),
        }
