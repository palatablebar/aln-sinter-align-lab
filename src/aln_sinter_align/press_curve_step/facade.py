"""Facade implementing step-boundary invariant pressure gradient updates and epoch isolation."""

from __future__ import annotations

import math
from typing import AbstractSet, Mapping, Sequence

from aln_sinter_align.axial_delta_norm.dto import CompensatedPair
from aln_sinter_align.axial_delta_norm.facade import (
    dd_add,
    dd_mul,
    dd_sub,
    dd_to_float,
)
from aln_sinter_align.furnace_ver_wal.dto import SinterCurveVersion
from aln_sinter_align.press_curve_step.dto import (
    MicroGradBuffer,
    PressEpochState,
    PressStepReceipt,
    PressStepState,
)
from aln_sinter_align.sinter_tier_fold.dto import ShardFoldDelta, TierFoldAccumulator

_TARGET_DENSITY = 0.995
_MIN_PRESS_MPA = 5.0
_MAX_PRESS_MPA = 80.0


def gradient_terms_for_accumulator(
    acc: TierFoldAccumulator,
    curve_version: SinterCurveVersion,
) -> tuple[CompensatedPair, CompensatedPair, int]:
    """Compute the compensated press/soak gradient terms for one finalized tier.

    This is the single affine formula shared by incremental micro-batch
    accumulation and authoritative step-boundary finalization from a merged
    cell accumulator, guaranteeing both paths derive identical updates.
    """
    n_pair = (float(acc.active_count), 0.0)
    anchor_shift = dd_sub((acc.anchor_temp_c, 0.0), (curve_version.target_soak_c, 0.0))
    sum_temp_err = dd_add(acc.sum_dt, dd_mul(n_pair, anchor_shift))
    sum_dens_err = dd_sub(dd_mul(n_pair, (_TARGET_DENSITY, 0.0)), acc.sum_density)
    sum_ram_err = dd_sub(dd_mul(n_pair, (curve_version.base_press_mpa, 0.0)), acc.sum_ram)

    gp_term = dd_sub(
        dd_add(
            dd_mul((0.12, 0.0), sum_dens_err),
            dd_mul((0.04, 0.0), sum_ram_err),
        ),
        dd_mul((0.008, 0.0), sum_temp_err),
    )
    gs_term = dd_add(
        dd_mul((-0.05, 0.0), sum_temp_err),
        dd_mul((0.10, 0.0), sum_dens_err),
    )
    return gp_term, gs_term, acc.active_count


class PressCurveController:
    """Accumulates micro-batch gradients and applies norm-clipped decayed updates at step boundaries."""

    def __init__(self, initial_version: SinterCurveVersion) -> None:
        self._version = initial_version
        self._step_count = 0
        self._press_setpoint_mpa = initial_version.base_press_mpa
        self._soak_trim_c = 0.0
        self._discarded_stale_buffers = 0
        self._buffer = MicroGradBuffer(version_id=initial_version.version_id)

    def state(self) -> PressStepState:
        return PressStepState(
            version_id=self._version.version_id,
            step_count=self._step_count,
            press_setpoint_mpa=self._press_setpoint_mpa,
            soak_trim_c=self._soak_trim_c,
            pending_active_count=self._buffer.active_count,
            discarded_stale_buffers=self._discarded_stale_buffers,
        )

    def export_epoch(self) -> PressEpochState:
        """Export full restorable epoch including the uncommitted gradient buffer."""
        return PressEpochState(
            version_id=self._version.version_id,
            step_count=self._step_count,
            press_setpoint_mpa=self._press_setpoint_mpa,
            soak_trim_c=self._soak_trim_c,
            pending_active_count=self._buffer.active_count,
            pending_micro_batch_count=self._buffer.micro_batch_count,
            sum_grad_press=self._buffer.sum_grad_press,
            sum_grad_soak=self._buffer.sum_grad_soak,
            discarded_stale_buffers=self._discarded_stale_buffers,
        )

    def load_epoch(self, epoch: PressEpochState, curve_version: SinterCurveVersion | None = None) -> None:
        """Restore a previously exported epoch (used by restart recovery)."""
        if curve_version is not None:
            self._version = curve_version
        self._step_count = max(0, int(epoch.step_count))
        self._press_setpoint_mpa = float(epoch.press_setpoint_mpa)
        self._soak_trim_c = float(epoch.soak_trim_c)
        self._discarded_stale_buffers = int(epoch.discarded_stale_buffers)
        self._buffer = MicroGradBuffer(
            version_id=self._version.version_id,
            active_count=int(epoch.pending_active_count),
            micro_batch_count=int(epoch.pending_micro_batch_count),
            sum_grad_press=epoch.sum_grad_press,
            sum_grad_soak=epoch.sum_grad_soak,
        )

    def sync_version(
        self,
        curve_version: SinterCurveVersion,
        restore_step_count: int = 0,
        restore_press_mpa: float | None = None,
    ) -> bool:
        """Align controller to active curve version, discarding stale buffers on switch."""
        if curve_version.version_id == self._version.version_id:
            self._version = curve_version
            return False
        discarded = self._buffer.active_count > 0
        if discarded:
            self._discarded_stale_buffers += 1
        self._version = curve_version
        self._step_count = max(0, int(restore_step_count))
        self._press_setpoint_mpa = (
            float(restore_press_mpa)
            if restore_press_mpa is not None
            else curve_version.base_press_mpa
        )
        self._soak_trim_c = 0.0
        self._buffer = MicroGradBuffer(version_id=curve_version.version_id)
        return discarded

    def accumulate_delta(
        self,
        delta: ShardFoldDelta,
        curve_version: SinterCurveVersion,
        excluded_tiers: AbstractSet[str] = frozenset(),
    ) -> tuple[MicroGradBuffer, bool]:
        """Accumulate exact affine gradient sums from a shard fold delta without per-batch clipping."""
        stale_discarded = self.sync_version(curve_version)
        sum_gp = self._buffer.sum_grad_press
        sum_gs = self._buffer.sum_grad_soak
        added_count = 0

        for tid in sorted(delta.tier_deltas.keys()):
            if tid in excluded_tiers:
                continue
            acc = delta.tier_deltas[tid]
            if acc.active_count <= 0:
                continue
            gp_term, gs_term, count = gradient_terms_for_accumulator(acc, curve_version)
            sum_gp = dd_add(sum_gp, gp_term)
            sum_gs = dd_add(sum_gs, gs_term)
            added_count += count

        self._buffer = MicroGradBuffer(
            version_id=curve_version.version_id,
            active_count=self._buffer.active_count + added_count,
            micro_batch_count=self._buffer.micro_batch_count + (1 if added_count > 0 else 0),
            sum_grad_press=sum_gp,
            sum_grad_soak=sum_gs,
        )
        return self._buffer, stale_discarded

    def apply_epoch_from_accumulators(
        self,
        curve_version: SinterCurveVersion,
        accumulators: Mapping[str, TierFoldAccumulator],
        excluded_tiers: AbstractSet[str] = frozenset(),
    ) -> PressStepReceipt:
        """Authoritatively commit one step from finalized per-tier cell state.

        Used at a step boundary after all micro-batches of a furnace/segment
        epoch have been folded. Drift exclusion is decided once on the complete
        cell summary, so the resulting pressure setpoint equals the cell's
        standalone whole-batch run regardless of chunking, arrival order, or
        restart boundaries.
        """
        stale_discarded = self.sync_version(curve_version)
        sum_gp: CompensatedPair = (0.0, 0.0)
        sum_gs: CompensatedPair = (0.0, 0.0)
        total_count = 0
        included_batches = 0
        for tid in sorted(accumulators.keys()):
            if tid in excluded_tiers:
                continue
            acc = accumulators[tid]
            if acc.active_count <= 0:
                continue
            gp_term, gs_term, count = gradient_terms_for_accumulator(acc, curve_version)
            sum_gp = dd_add(sum_gp, gp_term)
            sum_gs = dd_add(sum_gs, gs_term)
            total_count += count
            included_batches += 1
        self._buffer = MicroGradBuffer(
            version_id=curve_version.version_id,
            active_count=total_count,
            micro_batch_count=included_batches,
            sum_grad_press=sum_gp,
            sum_grad_soak=sum_gs,
        )
        return self.apply_accumulated_step(curve_version)

    def apply_accumulated_step(
        self,
        curve_version: SinterCurveVersion,
    ) -> PressStepReceipt:
        """Divide by total accumulated active count, apply L2 clip + decay, and commit step."""
        stale_discarded = self.sync_version(curve_version)
        n = self._buffer.active_count
        if n <= 0:
            return PressStepReceipt(
                version_id=curve_version.version_id,
                step_index=self._step_count,
                was_applied=False,
                active_count=0,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                effective_lr=0.0,
                press_setpoint_mpa=self._press_setpoint_mpa,
                soak_trim_c=self._soak_trim_c,
                stale_buffer_discarded=stale_discarded,
            )

        mean_gp = dd_to_float(self._buffer.sum_grad_press) / float(n)
        mean_gs = dd_to_float(self._buffer.sum_grad_soak) / float(n)
        raw_norm = math.hypot(mean_gp, mean_gs)
        clip_limit = max(curve_version.grad_clip_norm, 1e-9)

        if raw_norm > clip_limit:
            scale = clip_limit / raw_norm
            mean_gp *= scale
            mean_gs *= scale
            clipped_norm = clip_limit
            was_clipped = True
        else:
            clipped_norm = raw_norm
            was_clipped = False

        eff_lr = curve_version.lr_step * (curve_version.decay_rate ** self._step_count)
        next_press = self._press_setpoint_mpa + eff_lr * mean_gp
        self._press_setpoint_mpa = max(_MIN_PRESS_MPA, min(_MAX_PRESS_MPA, next_press))
        self._soak_trim_c += eff_lr * mean_gs
        self._step_count += 1
        self._buffer = MicroGradBuffer(version_id=curve_version.version_id)

        return PressStepReceipt(
            version_id=curve_version.version_id,
            step_index=self._step_count,
            was_applied=True,
            active_count=n,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            effective_lr=eff_lr,
            press_setpoint_mpa=self._press_setpoint_mpa,
            soak_trim_c=self._soak_trim_c,
            stale_buffer_discarded=stale_discarded,
        )


class CellPressRegistry:
    """One independent :class:`PressCurveController` per furnace/segment cell.

    Each cell owns its step count, hydraulic setpoint, soak trim, and pending
    micro-batch gradient buffer, so pressure feedback for one furnace-segment
    is mathematically identical to running that cell's whole batch alone.
    """

    def __init__(self, initial_version: SinterCurveVersion) -> None:
        self._version = initial_version
        self._controllers: dict[str, PressCurveController] = {}

    def cell_keys(self) -> list[str]:
        return sorted(self._controllers.keys())

    def get(self, cell_key: str, curve_version: SinterCurveVersion | None = None) -> PressCurveController:
        controller = self._controllers.get(cell_key)
        if controller is None:
            controller = PressCurveController(curve_version or self._version)
            self._controllers[cell_key] = controller
        return controller

    def accumulate(
        self,
        cell_key: str,
        delta: ShardFoldDelta,
        curve_version: SinterCurveVersion,
        excluded_tiers: AbstractSet[str] = frozenset(),
    ) -> tuple[MicroGradBuffer, bool]:
        return self.get(cell_key, curve_version).accumulate_delta(delta, curve_version, excluded_tiers)

    def apply_step(self, cell_key: str, curve_version: SinterCurveVersion) -> PressStepReceipt:
        return self.get(cell_key, curve_version).apply_accumulated_step(curve_version)

    def apply_epoch_from_accumulators(
        self,
        cell_key: str,
        curve_version: SinterCurveVersion,
        accumulators: Mapping[str, TierFoldAccumulator],
        excluded_tiers: AbstractSet[str] = frozenset(),
    ) -> PressStepReceipt:
        """Commit one boundary step for a cell from its finalized fold state."""
        return self.get(cell_key, curve_version).apply_epoch_from_accumulators(
            curve_version, accumulators, excluded_tiers
        )

    def apply_all(
        self,
        curve_version: SinterCurveVersion,
        cell_keys: Sequence[str] | None = None,
    ) -> dict[str, PressStepReceipt]:
        keys = sorted(self._controllers.keys()) if cell_keys is None else sorted(cell_keys)
        return {key: self.apply_step(key, curve_version) for key in keys}

    def state(self, cell_key: str) -> PressStepState:
        return self.get(cell_key).state()

    def states(self) -> dict[str, PressStepState]:
        return {key: controller.state() for key, controller in sorted(self._controllers.items())}

    def export_all(self) -> dict[str, PressEpochState]:
        return {key: controller.export_epoch() for key, controller in sorted(self._controllers.items())}

    def restore_all(
        self,
        epochs: Mapping[str, PressEpochState],
        curve_version: SinterCurveVersion,
    ) -> None:
        """Rebuild per-cell controllers from persisted epochs after restart."""
        self._version = curve_version
        self._controllers.clear()
        for cell_key, epoch in sorted(epochs.items()):
            controller = PressCurveController(curve_version)
            controller.load_epoch(epoch, curve_version)
            self._controllers[cell_key] = controller

    def reset(self) -> None:
        self._controllers.clear()
