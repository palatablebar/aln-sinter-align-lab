"""Facade implementing step-boundary invariant pressure gradient updates and epoch isolation."""

from __future__ import annotations

import math
from typing import AbstractSet

from aln_sinter_align.axial_delta_norm.facade import (
    dd_add,
    dd_mul,
    dd_sub,
    dd_to_float,
)
from aln_sinter_align.furnace_ver_wal.dto import SinterCurveVersion
from aln_sinter_align.press_curve_step.dto import (
    MicroGradBuffer,
    PressStepReceipt,
    PressStepState,
)
from aln_sinter_align.sinter_tier_fold.dto import ShardFoldDelta

_TARGET_DENSITY = 0.995
_MIN_PRESS_MPA = 5.0
_MAX_PRESS_MPA = 80.0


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
            sum_gp = dd_add(sum_gp, gp_term)
            sum_gs = dd_add(sum_gs, gs_term)
            added_count += acc.active_count

        self._buffer = MicroGradBuffer(
            version_id=curve_version.version_id,
            active_count=self._buffer.active_count + added_count,
            micro_batch_count=self._buffer.micro_batch_count + (1 if added_count > 0 else 0),
            sum_grad_press=sum_gp,
            sum_grad_soak=sum_gs,
        )
        return self._buffer, stale_discarded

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
