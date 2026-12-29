"""Whole-parent counterfactual credit with fixed greedy scorer measurements."""

import math
import time


def cf_alpha(config):
    """Return the whole-chain reward and baseline weight (only used for enabled K>=2)."""
    return float(((config.get("asr") or {}).get("segment_cf") or {}).get("alpha", 1.0))


def cf_beta(config):
    """Return the enabled counterfactual weight, or None without changing legacy behavior."""
    asr = config.get("asr") if hasattr(config, "get") else getattr(config, "asr", None)
    options = (asr or {}).get("segment_cf") or {}
    if not options.get("enable", False):
        return None
    if ((asr or {}).get("segment_credit") or {}).get("enable", False):
        raise ValueError(
            "Counterfactual credit and aligner segcredit (asr.segment_credit.enable) are mutually exclusive"
        )
    if options.get("single_segment", False):
        raise ValueError("asr.segment_cf.single_segment=true is unsupported: K=1 must keep its shared reward")
    if (config.get("algorithm") or {}).get("adv_estimator") != "remax":
        raise ValueError("Counterfactual segment credit requires algorithm.adv_estimator=remax")
    beta = float(options.get("beta", 0.5))
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("asr.segment_cf.beta must be a finite non-negative number")
    alpha = cf_alpha(config)
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("asr.segment_cf.alpha must be a finite non-negative number")
    if alpha == 0 and beta == 0:
        raise ValueError("asr.segment_cf.alpha and beta cannot both be zero")
    timeout = float(options.get("timeout_seconds", 60.0))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("asr.segment_cf.timeout_seconds must be a finite positive number")
    return beta


def cf_duration_scale_cap(config):
    """Return the cap for scaling d_i by parent / segment audio duration, or None when off (default)."""
    cap = ((config.get("asr") or {}).get("segment_cf") or {}).get("duration_scale_cap")
    if cap is None:
        return None
    cap = float(cap)
    if not math.isfinite(cap) or cap < 1:
        raise ValueError("asr.segment_cf.duration_scale_cap must be a finite number >= 1")
    return cap


def duration_scales(paths, cap):
    """Return min(cap, parent duration / segment duration) from random_split's trailing #start%:end% ranges."""
    fractions = []
    for path in paths:
        start, _, end = (path.rpartition("#")[2] if isinstance(path, str) else "").partition(":")
        if not (start.endswith("%") and end.endswith("%")):
            raise ValueError(f"duration_scale_cap needs random_split percentage ranges, got {path!r}")
        fractions.append(float(end[:-1]) - float(start[:-1]))
    total = sum(fractions)
    return [min(cap, total / fraction) for fraction in fractions]


def cf_segment_normalize(config):
    """Return True when per-segment d_i is standardized across the n samples of a prompt (default off)."""
    options = (config.get("asr") or {}).get("segment_cf") or {}
    enabled = options.get("normalize_per_segment", False)
    if not isinstance(enabled, bool):
        raise ValueError("asr.segment_cf.normalize_per_segment must be a boolean")
    if enabled and cf_beta(config) is None:
        raise ValueError("asr.segment_cf.normalize_per_segment requires asr.segment_cf.enable=true")
    return enabled


def cf_segment_center(config):
    """Return False to scale per-segment d_i by its RMS without subtracting the mean (default True)."""
    options = (config.get("asr") or {}).get("segment_cf") or {}
    center = options.get("normalize_per_segment_center", True)
    if not isinstance(center, bool):
        raise ValueError("asr.segment_cf.normalize_per_segment_center must be a boolean")
    if not center and not cf_segment_normalize(config):
        raise ValueError("asr.segment_cf.normalize_per_segment_center=false requires normalize_per_segment=true")
    return center


def cf_rms_floor(config):
    """Lower bound on the per-segment RMS when normalize_per_segment_center=false (default 0.0: off)."""
    floor = ((config.get("asr") or {}).get("segment_cf") or {}).get("rms_floor", 0.0)
    if isinstance(floor, bool) or not isinstance(floor, int | float) or not 0 <= floor < math.inf:
        raise ValueError("asr.segment_cf.rms_floor must be a finite number >= 0")
    if floor > 0 and cf_segment_center(config):
        raise ValueError("asr.segment_cf.rms_floor > 0 requires normalize_per_segment_center=false")
    return float(floor)


def segment_group_stats(keys, scores, skip, epsilon=1e-6, center=True, rms_floor=0.0):
    """Standardize scalar scores within (uid, segment) groups across sessions, GRPO-style.

    Keys follow the V1 multi-output contract ``{uid}_{session}_{segment}``. Groups of one keep
    mean 0 / std 1 and zero-variance groups map to 0, matching compute_grpo_outcome_advantage.
    With ``center=False`` the scale is the group RMS and the shift is 0, so signs never flip;
    groups of one map to 0 (infinite scale) and all-zero groups stay 0; a nonzero RMS below
    ``rms_floor`` is raised to ``rms_floor``.
    Returns the per-row (shift, scale + epsilon) pair, or None for skipped (padding) rows.
    """
    import torch

    groups = {}
    for row, (key, ignore) in enumerate(zip(keys, skip, strict=True)):
        if ignore:
            continue
        uid, _session, segment = key.rsplit("_", 2)
        groups.setdefault((uid, segment), []).append(row)
    stats = [None] * len(keys)
    for rows in groups.values():
        if not center:
            values = torch.tensor([scores[row] for row in rows], dtype=torch.float64)
            mean, std = 0.0, math.inf if len(rows) == 1 else values.square().mean().sqrt().item()
            std = max(std, rms_floor) if std > 0 else std
        elif len(rows) == 1:
            mean, std = 0.0, 1.0
        else:
            values = torch.tensor([scores[row] for row in rows], dtype=torch.float64)
            mean, std = values.mean().item(), values.std().item()
        for row in rows:
            stats[row] = (mean, std + epsilon)
    return stats


def counterfactual_scores(score, sampled, greedy, *, reward=None, timeout_seconds=None, uid=None):
    """Score whole-parent replacements with a cooperative deadline between scorer calls."""
    if not isinstance(sampled, list | tuple) or not isinstance(greedy, list | tuple):
        raise ValueError("segcf requires sampled and greedy segment lists")
    if not sampled or len(sampled) != len(greedy):
        raise ValueError("segcf requires equal K>=1 sampled and greedy segment lists")
    if any(not isinstance(text, str) for text in (*sampled, *greedy)):
        raise ValueError("segcf requires string segment responses")
    if timeout_seconds is not None and (not math.isfinite(timeout_seconds) or timeout_seconds <= 0):
        raise ValueError("asr.segment_cf.timeout_seconds must be a finite positive number")
    start = time.perf_counter()
    deadline = None if timeout_seconds is None else start + timeout_seconds

    def evaluate(candidate, label):
        context = f"segcf uid={uid!r} K={len(sampled)} candidate={label}"
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeoutError(f"{context}: scoring deadline exceeded ({timeout_seconds}s)")
        try:
            value = float(score(candidate))
        except Exception as error:
            raise RuntimeError(f"{context}: scorer failed: {error}") from error
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeoutError(f"{context}: scoring deadline exceeded ({timeout_seconds}s)")
        return value

    sampled_reward = evaluate(list(sampled), "sampled") if reward is None else float(reward)
    greedy_reward = evaluate(list(greedy), "greedy")
    deltas = [
        evaluate(list(greedy[:index]) + [text] + list(greedy[index + 1 :]), f"segment[{index}]") - greedy_reward
        for index, text in enumerate(sampled)
    ]
    gap = sampled_reward - greedy_reward
    return {
        "R": sampled_reward,
        "R_greedy": greedy_reward,
        "gap": gap,
        "d": deltas,
        "sum_d": sum(deltas),
        "interaction": gap - sum(deltas),
        "score_calls": len(sampled) + 1 + (reward is None),
        "seconds": time.perf_counter() - start,
    }
