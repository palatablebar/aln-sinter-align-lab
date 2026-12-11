"""Top-level pipeline coordinator wiring all seven domain subpackages.

The coordinator is the batch-invariant alignment orchestrator. Since the
phase-2 mixed-micro-batch packing upgrade, every aggregation coordinate is a
``(furnace_id, segment_id, tier_id)`` cell: a mixed stream of several furnaces
and sintering segments is folded into independent per-cell compensated states,
each with its own pressure epoch, while a single idempotent WAL bundle commit
keeps the fast mixed-pack path.
"""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import replace
from typing import Any, Sequence

from aln_sinter_align.axial_delta_norm.facade import AxialNormalizer
from aln_sinter_align.furnace_ver_wal.dto import (
    CommitConflictError,
    SinterCurveVersion,
)
from aln_sinter_align.furnace_ver_wal.facade import FurnaceVersionWal
from aln_sinter_align.grain_drift_fence.facade import GrainDriftMonitor
from aln_sinter_align.press_curve_step.dto import PressEpochState, PressStepState
from aln_sinter_align.press_curve_step.facade import CellPressRegistry
from aln_sinter_align.ram_stack_ingest.dto import (
    AxialProbeSample,
    CellCoordinate,
    IngestPolicy,
)
from aln_sinter_align.ram_stack_ingest.facade import (
    AdaptivePackPlanner,
    RamStackIngestor,
    parse_raw_samples,
    sample_cell_coordinate,
)
from aln_sinter_align.sinter_parity_bench.facade import (
    SinterParityBench,
    generate_synthetic_sinter_samples,
)
from aln_sinter_align.sinter_tier_fold.facade import CellFoldRegistry

_CELL_SEP = "\x1f"


def _bundle_digest(summaries: dict[str, Any]) -> str:
    hasher = hashlib.sha256()
    for key in sorted(summaries):
        hasher.update(f"{key}:{summaries[key].canonical_digest}|".encode("utf-8"))
    return hasher.hexdigest()[:24]


class AlnSinterCoordinator:
    """Thread-safe orchestrator with furnace/segment cell isolation and WAL resume."""

    def __init__(
        self,
        db_path: str = ":memory:",
        ingest_policy: IngestPolicy | None = None,
        isolation_mode: str | None = None,
        **options: Any,
    ) -> None:
        self._lock = threading.RLock()
        self._wal = FurnaceVersionWal(db_path=db_path)

        mode = (
            isolation_mode
            or options.get("segment_isolation_mode")
            or options.get("isolation_mode")
            or "auto"
        )
        policy = ingest_policy or options.get("policy") or IngestPolicy(
            segment_isolation_mode=str(mode), exclude_late=True
        )
        if ingest_policy is None and options.get("policy") is None and mode is not None:
            try:
                policy = replace(policy, segment_isolation_mode=str(mode))
            except (TypeError, ValueError):
                policy = IngestPolicy(
                    segment_isolation_mode=str(mode), exclude_late=bool(policy.exclude_late)
                )
        # The alignment interface is strict about overdue arrivals by default.
        if not policy.exclude_late:
            policy = replace(policy, exclude_late=True)

        self._policy = policy
        self._ingestor = RamStackIngestor(policy)
        self._planner = AdaptivePackPlanner(policy)
        self._normalizer = AxialNormalizer()
        self._fold = CellFoldRegistry()
        self._bench = SinterParityBench()

        active_ver = self._wal.get_active_version()
        self._press = CellPressRegistry(active_ver)
        self._drift = GrainDriftMonitor(active_ver)
        self._last_watermark_ms = 0
        self._total_future_quarantined = 0
        self._total_late_overdue = 0
        self._reload_version_state(active_ver)

    @property
    def policy(self) -> IngestPolicy:
        return self._policy

    @property
    def pack_planner(self) -> AdaptivePackPlanner:
        return self._planner

    @staticmethod
    def _neutral_press_state(version: SinterCurveVersion) -> dict[str, Any]:
        """Legacy-shaped press state for a batch that touched no active cell."""
        return PressStepState(
            version_id=version.version_id,
            step_count=0,
            press_setpoint_mpa=version.base_press_mpa,
            soak_trim_c=0.0,
            pending_active_count=0,
            discarded_stale_buffers=0,
        ).to_dict()

    def close(self) -> None:
        with self._lock:
            self._wal.close()

    # ------------------------------------------------------------------ recovery
    def _reload_version_state(self, version: SinterCurveVersion) -> None:
        """Restore per-cell fold checkpoints and press epochs from the WAL."""
        ckpts = self._wal.load_cell_checkpoints(version.version_id)
        press_rows = self._wal.load_cell_press_states(version.version_id)

        snapshot: dict[str, dict[str, Any]] = {}
        coordinates: dict[str, CellCoordinate] = {}
        for cell_key, tiers in ckpts.items():
            snapshot[cell_key] = {tid: row.accumulator for tid, row in tiers.items()}
            first = next(iter(tiers.values()))
            coordinates[cell_key] = CellCoordinate(first.furnace_id, first.segment_id)
        self._fold.load_snapshot(snapshot, coordinates)

        epochs: dict[str, PressEpochState] = {}
        for cell_key, row in press_rows.items():
            epochs[cell_key] = PressEpochState(
                version_id=row.version_id,
                step_count=row.step_count,
                press_setpoint_mpa=row.press_setpoint_mpa,
                soak_trim_c=row.soak_trim_c,
                pending_active_count=row.pending_active_count,
                pending_micro_batch_count=row.pending_micro_batch_count,
                sum_grad_press=row.sum_grad_press,
                sum_grad_soak=row.sum_grad_soak,
                discarded_stale_buffers=row.discarded_stale_buffers,
            )
        self._press.restore_all(epochs, version)

        for key, summary in self._fold.summarize_all().items():
            if summary.total_active_count > 0:
                self._drift.evaluate_stack(summary, version)

    # ------------------------------------------------------------------ parsing
    @staticmethod
    def _parse_samples(
        samples: Sequence[AxialProbeSample | dict[str, Any]],
    ) -> list[AxialProbeSample]:
        parsed: list[AxialProbeSample] = []
        raw_dicts: list[dict[str, Any]] = []
        for item in samples:
            if isinstance(item, AxialProbeSample):
                parsed.append(item)
            else:
                raw_dicts.append(item)
        if raw_dicts:
            parsed.extend(parse_raw_samples(raw_dicts))
        return parsed

    def _cell_diagnostics(
        self,
        cell_records: dict[CellCoordinate, list[Any]],
    ) -> tuple[list[str], dict[str, list[str]]]:
        zero_variance: list[str] = []
        zero_variance_cells: dict[str, list[str]] = {}
        for coord, records in sorted(cell_records.items(), key=lambda kv: kv[0].key):
            norm = self._normalizer.normalize_records(records)
            zv = list(norm.zero_variance_tiers)
            zero_variance_cells[coord.key] = zv
            zero_variance.extend(zv)
        return sorted(set(zero_variance)), zero_variance_cells

    def _cell_state_payload(
        self,
        version: SinterCurveVersion,
        summaries: dict[str, Any] | None = None,
    ) -> tuple[dict[str, dict[str, Any]], list[str], dict[str, float], dict[str, Any]]:
        """Evaluate per-cell drift and serialize the full cell view."""
        if summaries is None:
            summaries = self._fold.summarize_all()
        cells: dict[str, dict[str, Any]] = {}
        isolated_labels: list[str] = []
        weights_flat: dict[str, float] = {}
        for key, summary in sorted(summaries.items()):
            coord = self._fold.coordinate(key) if key in self._fold.cell_keys() else CellCoordinate.parse(key)
            drift_rep = self._drift.evaluate_stack(summary, version)
            press_state = self._press.states().get(key)
            cells[key] = {
                "cell_key": key,
                "furnace_id": coord.furnace_id,
                "segment_id": coord.segment_id,
                "active_count": summary.total_active_count,
                "masked_count": summary.total_masked_count,
                "stack_axial_span_c": summary.stack_axial_span_c,
                "stack_mean_temp_c": summary.stack_mean_temp_c,
                "checkpoint_digest": summary.canonical_digest,
                "isolated_tiers": list(drift_rep.isolated_tiers),
                "tier_weights": dict(drift_rep.tier_weights),
                "press_state": press_state.to_dict() if press_state is not None else None,
                "tiers": {tid: res.to_dict() for tid, res in sorted(summary.tier_results.items())},
            }
            for tid in drift_rep.isolated_tiers:
                isolated_labels.append(coord.qualified_tier_key(tid) if len(cells) > 1 else tid)
            for tid, weight in drift_rep.tier_weights.items():
                weights_flat[coord.qualified_tier_key(tid)] = weight
        return cells, sorted(set(isolated_labels)), weights_flat, _bundle_digest(summaries)

    # ------------------------------------------------------------- main submit
    def process_stack_batch(
        self,
        samples: Sequence[AxialProbeSample | dict[str, Any]],
        commit_key: str,
        shard_id: str = "S0",
        watermark_ms: int | None = None,
        step_commit: bool = True,
    ) -> dict[str, Any]:
        """Ingest, cell-fold, persist an idempotent bundle, and update per-cell press."""
        if not commit_key or not str(commit_key).strip():
            raise ValueError("commit_key must be non-empty")
        parsed = self._parse_samples(samples)

        with self._lock:
            t0 = time.perf_counter()
            version = self._wal.get_active_version()
            ing = self._ingestor.ingest(parsed, watermark_ms=watermark_ms)
            all_recs = ing.active_records + ing.masked_records

            cell_records: dict[CellCoordinate, list[Any]] = {}
            for rec in all_recs:
                coord = sample_cell_coordinate(rec.sample)
                cell_records.setdefault(coord, []).append(rec)

            plan = self._planner.plan(parsed)

            existing = self._wal.get_commit(commit_key)
            if existing is not None and existing.payload_digest != ing.batch_digest:
                raise CommitConflictError(
                    f"commit_key={commit_key} digest mismatch on replay"
                )

            zero_var_tiers, zero_var_cells = self._cell_diagnostics(cell_records)

            if existing is not None:
                self._planner.observe_latency_ms((time.perf_counter() - t0) * 1000.0)
                return self._replay_response(
                    commit_key=commit_key,
                    version=version,
                    lock_rev=version.lock_rev,
                    ing=ing,
                    zero_var_tiers=zero_var_tiers,
                    zero_var_cells=zero_var_cells,
                    plan=plan,
                )

            # Build one cell-tagged delta per touched (furnace, segment).
            deltas: list[Any] = []
            for coord in sorted(cell_records, key=lambda c: c.key):
                delta = self._fold.fold_delta(
                    coord, cell_records[coord], shard_id=shard_id, version_id=version.version_id
                )
                deltas.append(delta)
            bundle = self._fold.build_bundle(version.version_id, deltas)

            # Apply fold state first (the WAL bundle below records this exact state).
            summaries = self._fold.apply_bundle(bundle)

            # Per-cell drift fencing decides excluded outlier tiers for pressure.
            isolated_by_cell: dict[str, frozenset[str]] = {}
            for key, summary in summaries.items():
                drift_rep = self._drift.evaluate_stack(summary, version)
                isolated_by_cell[key] = frozenset(drift_rep.isolated_tiers)

            receipts: dict[str, dict[str, Any]] = {}
            for delta in deltas:
                key = delta.cell_key
                self._press.accumulate(
                    key,
                    delta,
                    version,
                    excluded_tiers=isolated_by_cell.get(key, frozenset()),
                )
                if step_commit:
                    receipt = self._press.apply_step(key, version)
                    receipts[key] = receipt.to_dict()

            cell_snapshots = self._fold.snapshot()
            all_summaries = self._fold.summarize_all()
            cell_results = {
                key: {tid: res for tid, res in summary.tier_results.items()}
                for key, summary in all_summaries.items()
            }
            press_epochs = self._press.export_all()

            outcome = self._wal.commit_cell_bundle(
                commit_key=commit_key,
                version_id=version.version_id,
                shard_id=shard_id,
                watermark_ms=ing.watermark_ms,
                payload_digest=ing.batch_digest,
                bundle=bundle,
                cell_snapshots=cell_snapshots,
                cell_results=cell_results,
                press_epochs=press_epochs,
            )

            if outcome.idempotent_replay:
                # Cross-process duplicate race: resync authoritative state from WAL.
                self._reload_version_state(version)
                self._planner.observe_latency_ms((time.perf_counter() - t0) * 1000.0)
                return self._replay_response(
                    commit_key=commit_key,
                    version=version,
                    lock_rev=outcome.lock_rev,
                    ing=ing,
                    zero_var_tiers=zero_var_tiers,
                    zero_var_cells=zero_var_cells,
                    plan=plan,
                )

            self._last_watermark_ms = max(self._last_watermark_ms, ing.watermark_ms)
            self._total_future_quarantined += ing.future_count
            self._total_late_overdue += ing.overdue_count
            self._planner.observe_latency_ms((time.perf_counter() - t0) * 1000.0)

            cells_payload, isolated_labels, weights_flat, bundle_digest = self._cell_state_payload(
                version, all_summaries
            )
            primary_key = deltas[0].cell_key if deltas else None
            if len(deltas) == 1 and primary_key is not None:
                primary_press: dict[str, Any] = self._press.state(primary_key).to_dict()
            elif len(deltas) == 0:
                primary_press = self._neutral_press_state(version)
            else:
                primary_press = {
                    "multi_cell": True,
                    "cells": {k: s.to_dict() for k, s in self._press.states().items()},
                }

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
                "overdue_count": ing.overdue_count,
                "zero_variance_tiers": zero_var_tiers,
                "zero_variance_cells": zero_var_cells,
                "isolated_tiers": isolated_labels,
                "cell_count": len(deltas),
                "cells": cells_payload,
                "cell_press_states": {k: s.to_dict() for k, s in self._press.states().items()},
                "press_state": primary_press,
                "step_receipt": (
                    receipts.get(primary_key) if len(deltas) == 1 else {"cells": receipts}
                ),
                "stack_axial_span_c": max(
                    (s.stack_axial_span_c for s in all_summaries.values()), default=0.0
                ),
                "checkpoint_digest": (
                    all_summaries[primary_key].canonical_digest
                    if len(all_summaries) == 1 and primary_key in all_summaries
                    else bundle_digest
                ),
                "packing": plan.to_dict(),
            }

    def _replay_response(
        self,
        *,
        commit_key: str,
        version: SinterCurveVersion,
        lock_rev: int,
        ing: Any,
        zero_var_tiers: list[str],
        zero_var_cells: dict[str, list[str]],
        plan: Any,
    ) -> dict[str, Any]:
        cells_payload, isolated_labels, _weights, bundle_digest = self._cell_state_payload(version)
        press_states = self._press.states()
        primary_key = next(iter(press_states), None)
        if len(press_states) == 1 and primary_key is not None:
            press_state_payload: dict[str, Any] = press_states[primary_key].to_dict()
        elif not press_states:
            press_state_payload = self._neutral_press_state(version)
        else:
            press_state_payload = {
                "multi_cell": True,
                "cells": {k: s.to_dict() for k, s in press_states.items()},
            }
        return {
            "commit_key": commit_key,
            "idempotent_replay": True,
            "active_version": version.version_id,
            "lock_rev": lock_rev,
            "watermark_ms": ing.watermark_ms,
            "active_count": ing.active_count,
            "masked_count": ing.masked_count,
            "future_quarantined": ing.future_count,
            "late_count": ing.late_count,
            "overdue_count": ing.overdue_count,
            "zero_variance_tiers": zero_var_tiers,
            "zero_variance_cells": zero_var_cells,
            "isolated_tiers": isolated_labels,
            "cell_count": len(self._fold.cell_keys()),
            "cells": cells_payload,
            "cell_press_states": {k: s.to_dict() for k, s in press_states.items()},
            "press_state": press_state_payload,
            "checkpoint_digest": bundle_digest,
            "packing": plan.to_dict(),
        }

    def submit_incoming(
        self,
        samples: Sequence[AxialProbeSample | dict[str, Any]],
        commit_key: str,
        shard_id: str = "S0",
        watermark_ms: int | None = None,
        step_commit: bool = True,
        force_split: bool = False,
    ) -> dict[str, Any]:
        """Adaptive entry point: the planner chooses mixed pack or per-cell split.

        A mixed pack is one cell-isolated bundle commit. When guardrails or
        feedback demand a split, each cell receives a deterministic derived
        commit key so replay and restart stay idempotent.
        """
        parsed = self._parse_samples(samples)
        decision = self._planner.plan(parsed, force_split=force_split)
        if decision.action != "split_by_cell":
            return self.process_stack_batch(
                samples=parsed,
                commit_key=commit_key,
                shard_id=shard_id,
                watermark_ms=watermark_ms,
                step_commit=step_commit,
            )

        groups: dict[CellCoordinate, list[AxialProbeSample]] = {}
        for sample in parsed:
            coord = sample_cell_coordinate(sample)
            groups.setdefault(coord, []).append(sample)

        sub_results: list[dict[str, Any]] = []
        for coord in sorted(groups, key=lambda c: c.key):
            derived_key = f"{commit_key}::cell::{coord.commit_suffix()}"
            sub = self.process_stack_batch(
                samples=groups[coord],
                commit_key=derived_key,
                shard_id=shard_id,
                watermark_ms=watermark_ms,
                step_commit=step_commit,
            )
            sub_results.append(
                {
                    "cell_key": coord.key,
                    "furnace_id": coord.furnace_id,
                    "segment_id": coord.segment_id,
                    "commit_key": derived_key,
                    "result": sub,
                }
            )
        return {
            "commit_key": commit_key,
            "idempotent_replay": all(
                item["result"].get("idempotent_replay", False) for item in sub_results
            ),
            "packing": decision.to_dict(),
            "split": True,
            "sub_commits": sub_results,
            "cell_count": len(sub_results),
            "active_count": sum(item["result"].get("active_count", 0) for item in sub_results),
            "masked_count": sum(item["result"].get("masked_count", 0) for item in sub_results),
            "future_quarantined": sum(
                item["result"].get("future_quarantined", 0) for item in sub_results
            ),
            "cells": {
                item["cell_key"]: item["result"].get("cells", {}).get(item["cell_key"], {})
                for item in sub_results
            },
        }

    def flush_press_steps(self, cell_keys: Sequence[str] | None = None) -> dict[str, Any]:
        """Apply the unified step boundary for accumulated per-cell epochs.

        The step gradient is derived once from each cell's finalized fold
        accumulators with the final drift isolation decision, so chunking,
        concurrent arrival order, and restart boundaries cannot move the
        pressure setpoint away from the cell's standalone whole-batch result.
        """
        with self._lock:
            version = self._wal.get_active_version()
            summaries = self._fold.summarize_all()
            snapshots = self._fold.snapshot()
            keys = sorted(snapshots.keys()) if cell_keys is None else sorted(cell_keys)
            receipts: dict[str, dict[str, Any]] = {}
            for key in keys:
                summary = summaries.get(key)
                isolated: frozenset[str] = frozenset()
                if summary is not None:
                    drift_rep = self._drift.evaluate_stack(summary, version)
                    isolated = frozenset(drift_rep.isolated_tiers)
                receipt = self._press.apply_epoch_from_accumulators(
                    key, version, snapshots.get(key, {}), isolated
                )
                receipts[key] = receipt.to_dict()
            cell_results = {
                key: {tid: res for tid, res in summary.tier_results.items()}
                for key, summary in summaries.items()
            }
            self._wal.persist_cell_state(
                version.version_id,
                snapshots,
                cell_results,
                self._press.export_all(),
            )
            return {
                "active_version": version.version_id,
                "flushed_cells": sorted(receipts.keys()),
                "receipts": receipts,
                "press_states": {k: s.to_dict() for k, s in self._press.states().items()},
            }

    # ------------------------------------------------------------- version/rollback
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
        """Execute optimistic-locked version rollback or reversible cell-bundle retraction."""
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
                    "press_state": {
                        "cells": {k: s.to_dict() for k, s in self._press.states().items()}
                    },
                    "drift_epoch": self._drift.epoch_id,
                }
            if action == "retract":
                if not commit_key:
                    raise ValueError("commit_key is required for retract")
                res = self._wal.retract_cell_commit(commit_key, expected_lock_rev=expected_lock_rev)
                bundle = res.retracted_bundle
                if bundle is None:
                    raise RuntimeError("retract returned no cell bundle")
                self._fold.retract_bundle(bundle)
                version = res.active_version
                summaries = self._fold.summarize_all()
                isolated: list[str] = []
                for key, summary in summaries.items():
                    drift_rep = self._drift.evaluate_stack(summary, version)
                    isolated.extend(drift_rep.isolated_tiers)
                cell_results = {
                    key: {tid: res_t for tid, res_t in summary.tier_results.items()}
                    for key, summary in summaries.items()
                }
                self._wal.persist_cell_state(
                    version.version_id,
                    self._fold.snapshot(),
                    cell_results,
                    self._press.export_all(),
                )
                return {
                    "action": "retract",
                    "commit_key": commit_key,
                    "active_version": version.version_id,
                    "lock_rev": version.lock_rev,
                    "isolated_tiers": sorted(set(isolated)),
                    "checkpoint_digest": _bundle_digest(summaries),
                    "total_active_count": self._fold.total_active_count(),
                    "total_masked_count": self._fold.total_masked_count(),
                    "retracted_cells": sorted(bundle.cells.keys()),
                }
            raise ValueError(f"unsupported rollback action: {action}")

    # ------------------------------------------------------------------- queries
    def get_cells_snapshot(self) -> dict[str, Any]:
        """Return the structured per-furnace/segment cell alignment state."""
        with self._lock:
            version = self._wal.get_active_version()
            cells_payload, isolated, _weights, digest = self._cell_state_payload(version)
            return {
                "active_version": version.version_id,
                "lock_rev": version.lock_rev,
                "cell_count": len(cells_payload),
                "checkpoint_digest": digest,
                "isolated_tiers": isolated,
                "cells": cells_payload,
                "press_states": {k: s.to_dict() for k, s in self._press.states().items()},
            }

    def get_state_snapshot(self) -> dict[str, Any]:
        """Return active curve version, per-cell checkpoints, press setpoints, drift."""
        with self._lock:
            version = self._wal.get_active_version()
            cells_payload, isolated_labels, weights_flat, bundle_digest = self._cell_state_payload(version)
            summaries = self._fold.summarize_all()
            total_active = sum(s.total_active_count for s in summaries.values())
            total_masked = sum(s.total_masked_count for s in summaries.values())
            spans = [s.stack_axial_span_c for s in summaries.values()]
            weighted_means = []
            for summary in summaries.values():
                for res in summary.tier_results.values():
                    if not res.is_empty:
                        weighted_means.append((res.mean_temp_c, res.active_count))
            stack_mean = (
                sum(m * n for m, n in weighted_means) / total_active if total_active > 0 else 0.0
            )

            if len(cells_payload) == 1:
                only = next(iter(cells_payload.values()))
                tiers_flat = only["tiers"]
                press_state = only["press_state"] or version.to_dict()
                checkpoint_digest = only["checkpoint_digest"]
                tier_weights = only["tier_weights"]
            else:
                tiers_flat = {
                    f"{key}{_CELL_SEP}{tid}": res
                    for key, cell in cells_payload.items()
                    for tid, res in cell["tiers"].items()
                }
                press_state = {
                    "multi_cell": True,
                    "cells": {k: c["press_state"] for k, c in cells_payload.items()},
                }
                checkpoint_digest = bundle_digest
                tier_weights = weights_flat

            return {
                "active_version": version.to_dict(),
                "cell_count": len(cells_payload),
                "watermark_ms": self._last_watermark_ms,
                "total_active_count": total_active,
                "total_masked_count": total_masked,
                "total_future_quarantined": self._total_future_quarantined,
                "total_late_overdue": self._total_late_overdue,
                "stack_axial_span_c": max(spans, default=0.0),
                "stack_mean_temp_c": stack_mean,
                "checkpoint_digest": checkpoint_digest,
                "press_state": press_state,
                "isolated_tiers": isolated_labels,
                "tier_weights": tier_weights,
                "tiers": tiers_flat,
                "cells": cells_payload,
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
                "cell_count": len(self._fold.cell_keys()),
                "packing_decisions": self._planner.summarize_decisions(),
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
