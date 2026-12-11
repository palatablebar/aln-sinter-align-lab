"""Data contracts for micro-batch pressure curve gradient accumulation and version epochs."""

from __future__ import annotations

from dataclasses import dataclass

from aln_sinter_align.axial_delta_norm.dto import CompensatedPair


@dataclass(frozen=True, slots=True)
class MicroGradBuffer:
    """Uncommitted compensated gradient sums accumulated across micro-batches."""

    version_id: str
    active_count: int = 0
    micro_batch_count: int = 0
    sum_grad_press: CompensatedPair = (0.0, 0.0)
    sum_grad_soak: CompensatedPair = (0.0, 0.0)


@dataclass(frozen=True, slots=True)
class PressStepState:
    """Version-isolated hydraulic ram setpoint and soak trim state."""

    version_id: str
    step_count: int
    press_setpoint_mpa: float
    soak_trim_c: float
    pending_active_count: int
    discarded_stale_buffers: int

    def to_dict(self) -> dict[str, object]:
        return {
            "version_id": self.version_id,
            "step_count": self.step_count,
            "press_setpoint_mpa": self.press_setpoint_mpa,
            "soak_trim_c": self.soak_trim_c,
            "pending_active_count": self.pending_active_count,
            "discarded_stale_buffers": self.discarded_stale_buffers,
        }


@dataclass(frozen=True, slots=True)
class PressStepReceipt:
    """Diagnostic receipt returned when committing an accumulated pressure curve step."""

    version_id: str
    step_index: int
    was_applied: bool
    active_count: int
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    effective_lr: float
    press_setpoint_mpa: float
    soak_trim_c: float
    stale_buffer_discarded: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "version_id": self.version_id,
            "step_index": self.step_index,
            "was_applied": self.was_applied,
            "active_count": self.active_count,
            "raw_grad_norm": self.raw_grad_norm,
            "clipped_grad_norm": self.clipped_grad_norm,
            "was_clipped": self.was_clipped,
            "effective_lr": self.effective_lr,
            "press_setpoint_mpa": self.press_setpoint_mpa,
            "soak_trim_c": self.soak_trim_c,
            "stale_buffer_discarded": self.stale_buffer_discarded,
        }
