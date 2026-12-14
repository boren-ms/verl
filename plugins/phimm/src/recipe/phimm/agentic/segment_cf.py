"""Counterfactual per-segment reward (segcf) for multi-segment ASR rollouts.

A multi-segment trajectory normally gives every segment the same outcome reward
``R = R(s_1, ..., s_K)``. With ``asr.segment_cf.enable: true`` segment ``i``
instead gets ``R + beta * d_i`` where

    d_i = R(g_1, ..., g_{i-1}, s_i, g_{i+1}, ..., g_K) - R(g_1, ..., g_K)

is the change of the full-trajectory reward when only segment ``i`` of the
greedy (ReMax baseline) chain is replaced by the sampled segment. Every ``R``
is the configured trajectory scorer (``asr_vote.compute_score``) against the
whole parent reference and the same fixed greedy measurements that score the
sampled trajectory, so ``R(g)`` is the greedy chain rescored from its raw
measurements, never the baseline-collection sentinel ``score=0``.

No aligner, segment references, reference cuts or junction terms are used.
The greedy chain's own ``d_i`` is zero by construction and the ReMax baseline
is unchanged. For ``K=1``, ``d_1 = R - R(g)``; single-segment rows are only
credited with ``asr.segment_cf.single_segment: true`` (default: they keep R).
"""

from __future__ import annotations

import math
import time


def cf_options(config) -> dict:
    return (config.get("asr") or {}).get("segment_cf") or {}


def cf_beta(config) -> float:
    """Return the configured counterfactual weight, or 0 when disabled."""
    options = cf_options(config)
    if not options.get("enable", False):
        return 0.0
    beta = float(options.get("beta", 0.5))
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("asr.segment_cf.beta must be a finite non-negative number")
    return beta


def cf_single_segment(config) -> bool:
    """Whether K=1 rows also receive ``R + beta * (R - R(g))``."""
    return bool(cf_options(config).get("single_segment", False))


def counterfactual_scores(score, sampled, greedy, *, reward=None):
    """Return ``d_i`` and diagnostics for one sampled trajectory.

    ``score(texts) -> float`` must be the trajectory scorer with the fixed greedy
    measurements already bound. ``reward`` is the already computed ``R(sampled)``.
    """
    if len(sampled) != len(greedy) or not sampled:
        raise ValueError("segcf requires equal K>=1 sampled and greedy segment lists")
    start = time.perf_counter()
    r = float(score(list(sampled))) if reward is None else float(reward)
    rg = float(score(list(greedy)))
    d = [float(score(list(greedy[:i]) + [s] + list(greedy[i + 1 :]))) - rg for i, s in enumerate(sampled)]
    gap = r - rg
    return {
        "R": r,
        "R_greedy": rg,
        "gap": gap,
        "d": d,
        "sum_d": sum(d),
        # Interaction term: what the K single-segment replacements do not explain.
        "interaction": gap - sum(d),
        "seconds": time.perf_counter() - start,
    }
