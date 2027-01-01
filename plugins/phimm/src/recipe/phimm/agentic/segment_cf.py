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

import atexit
import math
import multiprocessing
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from concurrent.futures.process import BrokenProcessPool


class _PoolHandle:
    """Lifecycle-guarded wrapper around a shared ProcessPoolExecutor."""

    def __init__(self, workers: int):
        self.workers = workers
        self.lock = threading.Lock()
        self.closed = False
        self.pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))


_CF_POOL_LOCK = threading.Lock()
_CF_POOL: _PoolHandle | None = None


def cf_score_workers(config):
    """Return process-pool worker count for parallel counterfactual scoring (default 1: in-process)."""
    value = ((config.get("asr") or {}).get("segment_cf") or {}).get("score_workers", 1)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("asr.segment_cf.score_workers must be an integer >= 1")
    return value


def _destroy_cf_pool(handle: _PoolHandle | None) -> None:
    """Atomically close ``handle``, snapshot all spawned workers, shut down, and terminate/reap them."""
    if handle is None:
        return
    with handle.lock:
        if handle.closed:
            return
        handle.closed = True
        procs = list((getattr(handle.pool, "_processes", None) or {}).values())
        handle.pool.shutdown(wait=False, cancel_futures=True)
    for proc in procs:
        if proc.is_alive():
            proc.terminate()
    for proc in procs:
        proc.join(timeout=0.5)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=0.5)


def _shutdown_cf_pool():
    global _CF_POOL
    with _CF_POOL_LOCK:
        handle, _CF_POOL = _CF_POOL, None
    _destroy_cf_pool(handle)


def _invalidate_cf_pool(handle: _PoolHandle | None) -> None:
    """Atomically detach ``handle`` if it is still the shared pool, then terminate its workers."""
    global _CF_POOL
    with _CF_POOL_LOCK:
        if _CF_POOL is handle:
            _CF_POOL = None
    _destroy_cf_pool(handle)


atexit.register(_shutdown_cf_pool)


def _get_cf_pool(workers: int) -> _PoolHandle:
    global _CF_POOL
    stale = None
    with _CF_POOL_LOCK:
        if (
            _CF_POOL is None
            or _CF_POOL.closed
            or _CF_POOL.workers != workers
            or getattr(_CF_POOL.pool, "_broken", False)
        ):
            stale = _CF_POOL
            _CF_POOL = _PoolHandle(workers)
        handle = _CF_POOL
    if stale is not None:
        _destroy_cf_pool(stale)
    return handle


def _score_candidate_in_worker(args):
    config, score_row, candidate, extra_info = args
    from recipe.phimm.agentic.scoring import score_response

    return float(score_response(config, score_row, candidate, extra_info=extra_info)["score"])


def counterfactual_scores_parallel(
    config_dict,
    score_row,
    extra_info,
    sampled,
    greedy,
    *,
    reward=None,
    timeout_seconds=None,
    uid=None,
    workers: int = 1,
):
    """Parallel process-pool counterpart of ``counterfactual_scores`` (bypassing Python GIL).

    Produces bitwise-identical deltas to ``counterfactual_scores`` while enforcing the same
    overall ``timeout_seconds`` deadline across all candidate evaluations. Any timeout,
    broken pool, or cancellation atomically invalidates the shared pool and terminates its
    worker processes so no leaked children or broken pools persist.
    """
    if not isinstance(sampled, list | tuple) or not isinstance(greedy, list | tuple):
        raise ValueError("segcf requires sampled and greedy segment lists")
    if not sampled or len(sampled) != len(greedy):
        raise ValueError("segcf requires equal K>=1 sampled and greedy segment lists")
    if any(not isinstance(text, str) for text in (*sampled, *greedy)):
        raise ValueError("segcf requires string segment responses")
    if timeout_seconds is not None and (not math.isfinite(timeout_seconds) or timeout_seconds <= 0):
        raise ValueError("asr.segment_cf.timeout_seconds must be a finite positive number")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 2:
        raise ValueError("workers must be an integer >= 2 for counterfactual_scores_parallel")

    start = time.perf_counter()
    deadline = None if timeout_seconds is None else start + timeout_seconds
    candidates = []
    labels = []
    if reward is None:
        candidates.append(list(sampled))
        labels.append("sampled")
    candidates.append(list(greedy))
    labels.append("greedy")
    for index, text in enumerate(sampled):
        candidates.append(list(greedy[:index]) + [text] + list(greedy[index + 1 :]))
        labels.append(f"segment[{index}]")

    handle = _get_cf_pool(workers)
    futures = []
    values = []
    reset_pool = False
    try:
        with handle.lock:
            for label, candidate in zip(labels, candidates, strict=True):
                context = f"segcf uid={uid!r} K={len(sampled)} candidate={label}"
                if deadline is not None and time.perf_counter() >= deadline:
                    reset_pool = True
                    raise TimeoutError(f"{context}: scoring deadline exceeded ({timeout_seconds}s)")
                if handle.closed:
                    reset_pool = True
                    raise RuntimeError(f"{context}: scorer failed: scoring pool closed")
                try:
                    futures.append(
                        (
                            label,
                            handle.pool.submit(
                                _score_candidate_in_worker, (config_dict, score_row, candidate, extra_info)
                            ),
                        )
                    )
                except Exception as error:
                    reset_pool = True
                    raise RuntimeError(f"{context}: scorer failed: {error}") from error
        for label, future in futures:
            context = f"segcf uid={uid!r} K={len(sampled)} candidate={label}"
            remaining = None if deadline is None else deadline - time.perf_counter()
            if remaining is not None and remaining <= 0:
                reset_pool = True
                raise TimeoutError(f"{context}: scoring deadline exceeded ({timeout_seconds}s)")
            try:
                values.append(float(future.result(timeout=remaining)))
            except FuturesTimeoutError as error:
                reset_pool = True
                raise TimeoutError(f"{context}: scoring deadline exceeded ({timeout_seconds}s)") from error
            except BrokenProcessPool as error:
                reset_pool = True
                raise RuntimeError(f"{context}: scorer failed: {error}") from error
            except Exception as error:
                if getattr(handle.pool, "_broken", False):
                    reset_pool = True
                raise RuntimeError(f"{context}: scorer failed: {error}") from error
    except BaseException as exc:
        if reset_pool or not isinstance(exc, Exception) or getattr(handle.pool, "_broken", False):
            _invalidate_cf_pool(handle)
        else:
            for _, future in futures:
                future.cancel()
        raise

    pos = 0
    sampled_reward = values[pos] if reward is None else float(reward)
    if reward is None:
        pos += 1
    greedy_reward = values[pos]
    pos += 1
    deltas = [val - greedy_reward for val in values[pos:]]
    gap = sampled_reward - greedy_reward
    return {
        "R": sampled_reward,
        "R_greedy": greedy_reward,
        "gap": gap,
        "d": deltas,
        "sum_d": sum(deltas),
        "interaction": gap - sum(deltas),
        "score_calls": len(candidates),
        "seconds": time.perf_counter() - start,
    }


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
    cf_score_workers(config)
    cf_duration_scale_cap(config)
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
    options = (config.get("asr") or {}).get("segment_cf") or {}
    cap = options.get("duration_scale_cap")
    if cap is None:
        return None
    if isinstance(cap, bool) or not isinstance(cap, int | float):
        raise ValueError("asr.segment_cf.duration_scale_cap must be a finite positive number")
    cap = float(cap)
    if not math.isfinite(cap) or cap <= 0:
        raise ValueError("asr.segment_cf.duration_scale_cap must be a finite positive number")
    if not options.get("enable", False):
        raise ValueError("asr.segment_cf.duration_scale_cap requires asr.segment_cf.enable=true")
    return cap


def duration_scales(paths, cap):
    """Return min(cap, parent duration / segment duration) from random_split's trailing #start%:end% ranges.

    Validates that the segments form a complete, contiguous, non-overlapping partition of ``[0%, 100%]``.
    """
    if isinstance(cap, bool) or not isinstance(cap, int | float) or not math.isfinite(float(cap)) or float(cap) <= 0:
        raise ValueError("duration_scale_cap must be a finite positive number")
    cap = float(cap)
    if not paths:
        raise ValueError("duration_scales requires at least one segment path")
    starts, ends, fractions = [], [], []
    for path in paths:
        spec_path = path
        if isinstance(path, str) and path.startswith("{"):
            from verl.audio_source import audio_spec_source, parse_audio_spec

            spec = parse_audio_spec(path)
            if spec is not None:
                spec_path = audio_spec_source(spec)
        elif isinstance(path, dict):
            from verl.audio_source import audio_spec_source, parse_audio_spec

            spec = parse_audio_spec(path)
            if spec is not None:
                spec_path = audio_spec_source(spec)
        start, _, end = (spec_path.rpartition("#")[2] if isinstance(spec_path, str) else "").partition(":")
        if not (start.endswith("%") and end.endswith("%")):
            raise ValueError(f"duration_scale_cap needs random_split percentage ranges, got {path!r}")
        start_pct = float(start[:-1])
        end_pct = float(end[:-1])
        if not (math.isfinite(start_pct) and math.isfinite(end_pct) and 0.0 <= start_pct < end_pct <= 100.0):
            raise ValueError(f"duration_scale_cap needs 0 <= start < end <= 100 percentage range, got {path!r}")
        starts.append(start_pct)
        ends.append(end_pct)
        fractions.append(end_pct - start_pct)
    if not math.isclose(starts[0], 0.0, abs_tol=1e-6) or not math.isclose(ends[-1], 100.0, abs_tol=1e-6):
        raise ValueError(
            f"duration_scale_cap needs a complete [0%, 100%] partition, got [{starts[0]}%, ..., {ends[-1]}%]"
        )
    for index in range(1, len(starts)):
        if not math.isclose(starts[index], ends[index - 1], abs_tol=1e-6):
            raise ValueError(
                f"duration_scale_cap needs contiguous non-overlapping segments, "
                f"got segment {index - 1} ending at {ends[index - 1]}% and segment {index} starting at {starts[index]}%"
            )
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
