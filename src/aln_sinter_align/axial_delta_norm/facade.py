"""Compensated shifted-anchor axial moment computation and safe z-score normalization."""

from __future__ import annotations

import math
from typing import Sequence

from aln_sinter_align.axial_delta_norm.dto import (
    CompensatedPair,
    NormalizationBatchResult,
    NormalizationConfig,
    NormalizedProbeRecord,
    TierMomentStats,
)
from aln_sinter_align.ram_stack_ingest.dto import MaskedSampleRecord

_SPLIT_CONST = 134217729.0
_PROD_SAFE_BOUND = 1e140


def _two_sum(a: float, b: float) -> CompensatedPair:
    s = a + b
    v = s - a
    err = (a - (s - v)) + (b - v)
    return (s, err)


def _quick_two_sum(a: float, b: float) -> CompensatedPair:
    s = a + b
    err = b - (s - a)
    return (s, err)


def _two_prod(a: float, b: float) -> CompensatedPair:
    p = a * b
    if abs(a) > _PROD_SAFE_BOUND or abs(b) > _PROD_SAFE_BOUND:
        return (p, 0.0)
    ca = _SPLIT_CONST * a
    a_hi = ca - (ca - a)
    a_lo = a - a_hi
    cb = _SPLIT_CONST * b
    b_hi = cb - (cb - b)
    b_lo = b - b_hi
    err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return (p, err)


def dd_add(left: CompensatedPair, right: CompensatedPair) -> CompensatedPair:
    """Add two double-component compensated floats with ~106-bit significand precision."""
    s1, s2 = _two_sum(left[0], right[0])
    t1, t2 = _two_sum(left[1], right[1])
    s2 += t1
    s1, s2 = _quick_two_sum(s1, s2)
    s2 += t2
    return _quick_two_sum(s1, s2)


def dd_sub(left: CompensatedPair, right: CompensatedPair) -> CompensatedPair:
    """Subtract right compensated pair from left compensated pair."""
    return dd_add(left, (-right[0], -right[1]))


def dd_mul(left: CompensatedPair, right: CompensatedPair) -> CompensatedPair:
    """Multiply two double-component compensated floats."""
    p_hi, p_lo = _two_prod(left[0], right[0])
    p_lo += left[0] * right[1] + left[1] * right[0]
    return _quick_two_sum(p_hi, p_lo)


def dd_to_float(pair: CompensatedPair) -> float:
    """Collapse a compensated pair back to IEEE-754 float64."""
    return pair[0] + pair[1]


def pairwise_dd_sum(values: Sequence[CompensatedPair]) -> CompensatedPair:
    """Deterministic binary-tree compensated reduction over an ordered pair sequence."""
    n = len(values)
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        return values[0]
    level = list(values)
    while len(level) > 1:
        next_level: list[CompensatedPair] = []
        idx = 0
        limit = len(level)
        while idx < limit:
            if idx + 1 < limit:
                next_level.append(dd_add(level[idx], level[idx + 1]))
            else:
                next_level.append(level[idx])
            idx += 2
        level = next_level
    return level[0]


def dd_reanchor_moments(
    count: int,
    old_anchor: float,
    sum_dx: CompensatedPair,
    sum_dx2: CompensatedPair,
    new_anchor: float,
) -> tuple[CompensatedPair, CompensatedPair]:
    """Shift first and second residual sums from old_anchor to new_anchor accurately."""
    if count <= 0 or old_anchor == new_anchor:
        return sum_dx, sum_dx2
    shift = dd_sub((old_anchor, 0.0), (new_anchor, 0.0))
    n_pair = (float(count), 0.0)
    shift_sq = dd_mul(shift, shift)
    new_s1 = dd_add(sum_dx, dd_mul(n_pair, shift))
    cross = dd_mul((2.0, 0.0), dd_mul(shift, sum_dx))
    quad = dd_mul(n_pair, shift_sq)
    new_s2 = dd_add(sum_dx2, dd_add(cross, quad))
    return new_s1, new_s2


class AxialNormalizer:
    """Computes cancellation-safe axial thermal moments and safeguarded z-scores."""

    def __init__(self, config: NormalizationConfig | None = None) -> None:
        self._config = config or NormalizationConfig()

    @property
    def config(self) -> NormalizationConfig:
        return self._config

    def compute_tier_moments(
        self,
        records: Sequence[MaskedSampleRecord],
    ) -> dict[str, TierMomentStats]:
        """Compute shifted-anchor mean, variance, and std per axial tier."""
        grouped_active: dict[str, list[MaskedSampleRecord]] = {}
        masked_counts: dict[str, int] = {}
        all_tiers: set[str] = set()

        for rec in records:
            tid = rec.sample.tier_id
            all_tiers.add(tid)
            if rec.active_mask == 1:
                grouped_active.setdefault(tid, []).append(rec)
            else:
                masked_counts[tid] = masked_counts.get(tid, 0) + 1

        results: dict[str, TierMomentStats] = {}
        for tid in sorted(all_tiers):
            active = sorted(grouped_active.get(tid, []), key=lambda r: r.canonical_key)
            m_count = masked_counts.get(tid, 0)
            n = len(active)
            if n == 0:
                results[tid] = TierMomentStats(
                    tier_id=tid,
                    active_count=0,
                    masked_count=m_count,
                    anchor_temp_c=0.0,
                    mean_temp_c=0.0,
                    variance_c2=0.0,
                    std_c=0.0,
                    min_temp_c=0.0,
                    max_temp_c=0.0,
                    is_empty=True,
                    is_zero_variance=True,
                )
                continue

            temps = [r.sample.temp_c for r in active]
            min_t = min(temps)
            max_t = max(temps)
            anchor = min_t
            dx_pairs = [dd_sub((t, 0.0), (anchor, 0.0)) for t in temps]
            dx2_pairs = [dd_mul(dx, dx) for dx in dx_pairs]
            sum_dx = pairwise_dd_sum(dx_pairs)
            sum_dx2 = pairwise_dd_sum(dx2_pairs)

            mean_offset = dd_to_float(sum_dx) / float(n)
            mean_temp = dd_to_float(dd_add((anchor, 0.0), (mean_offset, 0.0)))

            inv_n = 1.0 / float(n)
            s1_sq = dd_mul(sum_dx, sum_dx)
            correction = dd_mul(s1_sq, (inv_n, 0.0))
            m2_val = dd_to_float(dd_sub(sum_dx2, correction))
            denom = float(max(n - self._config.ddof, 1))
            raw_var = m2_val / denom if n > self._config.ddof else 0.0

            if raw_var <= self._config.variance_floor or not math.isfinite(raw_var):
                variance = 0.0
                std_val = 0.0
                zero_var = True
            else:
                variance = raw_var
                std_val = math.sqrt(variance)
                zero_var = std_val <= self._config.std_eps

            results[tid] = TierMomentStats(
                tier_id=tid,
                active_count=n,
                masked_count=m_count,
                anchor_temp_c=anchor,
                mean_temp_c=mean_temp,
                variance_c2=variance,
                std_c=std_val,
                min_temp_c=min_t,
                max_temp_c=max_t,
                is_empty=False,
                is_zero_variance=zero_var,
            )
        return results

    def normalize_records(
        self,
        records: Sequence[MaskedSampleRecord],
        precomputed_moments: dict[str, TierMomentStats] | None = None,
    ) -> NormalizationBatchResult:
        """Center and scale each record while isolating masked and zero-variance tiers."""
        moments = precomputed_moments if precomputed_moments is not None else self.compute_tier_moments(records)
        normalized: list[NormalizedProbeRecord] = []

        for rec in sorted(records, key=lambda r: r.canonical_key):
            tid = rec.sample.tier_id
            stats = moments.get(tid)
            if rec.active_mask == 0 or stats is None or stats.is_empty:
                normalized.append(
                    NormalizedProbeRecord(
                        record=rec,
                        tier_mean_temp_c=stats.mean_temp_c if stats else 0.0,
                        centered_delta_c=0.0,
                        ref_delta_c=0.0,
                        z_score=0.0,
                        is_zero_variance_tier=True if stats is None else stats.is_zero_variance,
                    )
                )
                continue

            centered = rec.sample.temp_c - stats.mean_temp_c
            ref_delta = rec.sample.temp_c - rec.sample.ref_temp_c
            if stats.is_zero_variance or stats.std_c <= self._config.std_eps:
                z_val = 0.0
            else:
                raw_z = centered / stats.std_c
                limit = self._config.clip_z_limit
                z_val = max(-limit, min(limit, raw_z))

            normalized.append(
                NormalizedProbeRecord(
                    record=rec,
                    tier_mean_temp_c=stats.mean_temp_c,
                    centered_delta_c=centered,
                    ref_delta_c=ref_delta,
                    z_score=z_val,
                    is_zero_variance_tier=stats.is_zero_variance,
                )
            )

        zero_var_tiers = tuple(sorted(k for k, v in moments.items() if v.is_zero_variance))
        empty_tiers = tuple(sorted(k for k, v in moments.items() if v.is_empty))
        return NormalizationBatchResult(
            tier_moments=moments,
            normalized_records=tuple(normalized),
            zero_variance_tiers=zero_var_tiers,
            empty_tiers=empty_tiers,
        )
