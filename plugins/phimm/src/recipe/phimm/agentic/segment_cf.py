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
    if not math.isfinite(cap) or cap < 1:
        raise ValueError("duration_scale_cap must be a finite number >= 1")
    fractions = []
    previous_end = 0.0
    for path in paths:
        start, _, end = (path.rpartition("#")[2] if isinstance(path, str) else "").partition(":")
        if not (start.endswith("%") and end.endswith("%")):
            raise ValueError(f"duration_scale_cap needs random_split percentage ranges, got {path!r}")
        start, end = float(start[:-1]), float(end[:-1])
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= 100):
            raise ValueError(f"Invalid duration_scale_cap percentage range: {path!r}")
        if start != previous_end:
            raise ValueError("duration_scale_cap ranges must cover the parent contiguously from 0% to 100%")
        fractions.append(end - start)
        previous_end = end
    if previous_end != 100:
        raise ValueError("duration_scale_cap ranges must cover the parent contiguously from 0% to 100%")
    total = sum(fractions)
    return [min(cap, total / fraction) for fraction in fractions]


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
