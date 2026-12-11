"""Five-mode batch parity verifier, fault replay suite, and O(N) tracemalloc benchmark."""

from aln_sinter_align.sinter_parity_bench.dto import (
    BenchMetricsReport,
    FaultReplayReport,
    ParityAuditReport,
)
from aln_sinter_align.sinter_parity_bench.facade import (
    SinterParityBench,
    generate_synthetic_sinter_samples,
)

__all__ = [
    "BenchMetricsReport",
    "FaultReplayReport",
    "ParityAuditReport",
    "SinterParityBench",
    "generate_synthetic_sinter_samples",
]
