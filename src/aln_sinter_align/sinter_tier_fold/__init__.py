"""Multi-tier graphite die canonical pairwise folding, shard merge, and retraction."""

from aln_sinter_align.sinter_tier_fold.dto import (
    FoldInvariantError,
    ShardFoldDelta,
    StackFoldSummary,
    TierAggregateResult,
    TierFoldAccumulator,
)
from aln_sinter_align.sinter_tier_fold.facade import (
    AxialFoldEngine,
    finalize_stack_summary,
    finalize_tier_accumulator,
    merge_tier_accumulators,
    retract_tier_accumulator,
)

__all__ = [
    "AxialFoldEngine",
    "FoldInvariantError",
    "ShardFoldDelta",
    "StackFoldSummary",
    "TierAggregateResult",
    "TierFoldAccumulator",
    "finalize_stack_summary",
    "finalize_tier_accumulator",
    "merge_tier_accumulators",
    "retract_tier_accumulator",
]
