# Copyright 2026 Bo Ren
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Whole-parent counterfactual credit with fixed greedy scorer measurements."""

import math
import time


def cf_alpha(config):
    """Return the whole-chain reward and baseline weight (only used for enabled K>=min_segments)."""
    return float(((config.get("asr") or {}).get("segment_cf") or {}).get("alpha", 1.0))


def cf_min_segments(config):
    """Return the minimum segment count K for counterfactual credit and per-segment normalization (default 2)."""
    value = ((config.get("asr") or {}).get("segment_cf") or {}).get("min_segments", 2)
    if isinstance(value, bool) or not isinstance(value, int) or value < 2:
        raise ValueError("asr.segment_cf.min_segments must be an integer >= 2")
    return value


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
    cf_min_segments(config)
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


def cf_segment_normalize(config):
    """Return True when per-segment d_i is standardized across the n samples of a prompt (default off)."""
    options = (config.get("asr") or {}).get("segment_cf") or {}
    enabled = options.get("normalize_per_segment", False)
    if not isinstance(enabled, bool):
        raise ValueError("asr.segment_cf.normalize_per_segment must be a boolean")
    if enabled and cf_beta(config) is None:
        raise ValueError("asr.segment_cf.normalize_per_segment requires asr.segment_cf.enable=true")
    return enabled


def segment_group_stats(keys, scores, skip, epsilon=1e-6, min_segments=2, exclude=None):
    """Standardize scalar scores within (uid, segment) groups across sessions, GRPO-style.

    Keys follow the V1 multi-output contract ``{uid}_{session}_{segment}``. ``skip`` marks
    synthetic padding rows (excluded from both segment-count determination and group stats).
    Optional ``exclude`` marks real rows with no active response tokens (e.g., all-zero
    ``response_mask``): they still count toward their prompt's segment count ``K`` so a
    masked trailing segment never lowers ``K``, but they are excluded from the group's
    mean/std and receive ``None``. Prompts whose non-padding segment count
    ``max(segment_idx) + 1`` is below ``min_segments`` are also skipped (returning ``None``)
    so short/single-segment rows keep their original ReMax advantages. Groups of one keep
    mean 0 / std 1 and zero-variance groups map to 0, matching compute_grpo_outcome_advantage.
    """
    import torch

    if isinstance(min_segments, bool) or not isinstance(min_segments, int) or min_segments < 2:
        raise ValueError("min_segments must be an integer >= 2")
    if exclude is None:
        exclude = [False] * len(keys)

    parsed = []
    uid_max_segment = {}
    for row, (key, is_pad, is_excluded) in enumerate(zip(keys, skip, exclude, strict=True)):
        if is_pad:
            continue
        uid, _session, segment = key.rsplit("_", 2)
        seg_idx = int(segment)
        if seg_idx > uid_max_segment.get(uid, -1):
            uid_max_segment[uid] = seg_idx
        if not is_excluded:
            parsed.append((row, uid, segment))

    groups = {}
    for row, uid, segment in parsed:
        if uid_max_segment[uid] + 1 < min_segments:
            continue
        groups.setdefault((uid, segment), []).append(row)

    stats = [None] * len(keys)
    for rows in groups.values():
        if len(rows) == 1:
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
