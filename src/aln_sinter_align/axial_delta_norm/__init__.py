"""High-baseline axial temperature centering, compensated moments, and zero-variance guards."""

from aln_sinter_align.axial_delta_norm.dto import (
    CompensatedPair,
    NormalizationBatchResult,
    NormalizationConfig,
    NormalizedProbeRecord,
    TierMomentStats,
)
from aln_sinter_align.axial_delta_norm.facade import (
    AxialNormalizer,
    dd_add,
    dd_mul,
    dd_reanchor_moments,
    dd_sub,
    dd_to_float,
    pairwise_dd_sum,
)

__all__ = [
    "AxialNormalizer",
    "CompensatedPair",
    "NormalizationBatchResult",
    "NormalizationConfig",
    "NormalizedProbeRecord",
    "TierMomentStats",
    "dd_add",
    "dd_mul",
    "dd_reanchor_moments",
    "dd_sub",
    "dd_to_float",
    "pairwise_dd_sum",
]
