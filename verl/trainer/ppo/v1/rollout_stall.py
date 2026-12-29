# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""Opt-in, read-only rollout stall evidence; no sampling, cancellation or retry."""

import asyncio
import itertools
import json
import logging
import math
import os
import socket
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)
ENV = "VERL_ROLLOUT_STALL_TIMEOUT_SECONDS"
MAX_GROUPS = 16
MAX_TASKS = 64
MAX_FRAMES = 48
MAX_BYTES = 512 * 1024
# Never serialize tensor/audio buffers, arbitrary repr(), prompts or credentials.
FIELDS = {
    "uid",
    "session_id",
    "index",
    "data_source",
    "audio_path",
    "audio_file",
    "audio_chunk",
    "asr_segments",
    "extra_info",
    "id",
    "sample_id",
    "path",
    "offset",
    "start",
    "end",
    "start_sec",
    "end_sec",
    "duration",
    "segment_id",
    "segment_index",
    "global_steps",
    "request_id",
    "server_id",
    "partition_id",
    "validate",
    "status",
    "is_prompt",
}


def timeout_seconds():
    """Absent/zero disables all timing and RPCs; reject malformed opt-in values."""
    value = float(os.environ.get(ENV, "0"))
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{ENV} must be finite and nonnegative")
    return value


def metadata(value, depth=0, budget=None):
    """Copy bounded scalar identifiers only; share a node/character budget recursively."""
    if budget is None:
        budget = [128, 4096]
    if budget[0] <= 0 or budget[1] <= 0:
        return "<metadata limit>"
    budget[0] -= 1
    if value is None or type(value) in (bool, int, float):
        return value
    if isinstance(value, str):
        text = value[: min(1024, budget[1])]
        budget[1] -= len(text)
        return text
    if type(value).__module__.startswith("numpy") and getattr(value, "ndim", 1) == 0:
        return metadata(value.item(), depth, budget)
    if type(value).__module__.startswith("torch") and getattr(value, "ndim", 1) == 0:
        if getattr(getattr(value, "device", None), "type", None) == "cpu":
            return metadata(value.item(), depth, budget)
    if depth >= 4:
        return "<depth limit>"
    if isinstance(value, dict):
        priority = ["uid", "session_id", "index", "request_id", "server_id"]
        keys = priority + sorted(FIELDS - set(priority))
        return {k: metadata(value[k], depth + 1, budget) for k in keys if k in value and budget[0] > 0}
    if isinstance(value, list | tuple):
        return [metadata(v, depth + 1, budget) for v in value[:16] if budget[0] > 0]
    return f"<{type(value).__name__}; not read>"


def exception_info(error):
    """Return bounded exception text and traceback without serializing frame locals."""
    return {
        "type": type(error).__name__,
        "message": str(error)[:2048],
        "traceback": traceback.format_tb(error.__traceback__, limit=MAX_FRAMES),
    }


def task_snapshot(task):
    """Walk suspended coroutines and asyncio gather children, using no extra awaits.

    Task._fut_waiter / gather._children are best-effort CPython diagnostics only;
    their absence is safe and explicitly recorded through the available stack.
    """
    records, queue, seen = [], [task], set()
    frames_left = MAX_FRAMES
    while queue and len(records) < MAX_TASKS:
        current = queue.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        if not isinstance(current, asyncio.Task):
            queue.extend(itertools.islice(getattr(current, "_children", ()), MAX_TASKS))
            continue
        record = {"name": current.get_name(), "done": current.done(), "frames": []}
        if current.done():
            if current.cancelled():
                record["exception"] = {"type": "CancelledError"}
            elif (error := current.exception()) is not None:
                record["exception"] = exception_info(error)
        coro = current.get_coro()
        for _ in range(frames_left):
            frame = getattr(coro, "cr_frame", None) or getattr(coro, "gi_frame", None)
            if frame is None:
                break
            local = frame.f_locals
            # _shared() shields preprocessing; its existing local task is not a gather child.
            if isinstance(local.get("task"), asyncio.Task):
                queue.append(local["task"])
            info = {
                "file": frame.f_code.co_filename,
                "line": frame.f_lineno,
                "stage": frame.f_code.co_name,
                "metadata": metadata(local),
            }
            for name in ("prompt", "kwargs", "row", "trajectory"):
                if isinstance(local.get(name), dict):
                    info[name] = metadata(local[name])
            record["frames"].append(info)
            frames_left -= 1
            coro = getattr(coro, "cr_await", None) or getattr(coro, "gi_yieldfrom", None)
        waiter = getattr(current, "_fut_waiter", None)
        if waiter is not None:
            queue.append(waiter)
        records.append(record)
    return {"tasks": records, "truncated": bool(queue) or frames_left == 0}


def persist_evidence(kind, evidence):
    """Atomically replace one bounded file per role/PID and print the same JSON.

    Disk/log errors are isolated. The caller must still fail closed after this returns.
    Artifacts are local to the node; the launcher must retain/upload them before pool release.
    """
    try:
        evidence = {
            "kind": kind,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "observed_at": datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M:%S %Z"),
            **evidence,
        }
        payload = json.dumps(evidence, ensure_ascii=True)
        if len(payload) > MAX_BYTES:
            # Keep valid JSON and explicit truncation; never emit a cut JSON document.
            payload = json.dumps({"kind": kind, "truncated": True, "prefix": payload[: MAX_BYTES // 4]})
        try:
            directory = Path(os.environ.get("VERL_ROLLOUT_STALL_DIAG_DIR", "/tmp/verl-rollout-stall"))
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / f"{kind}-{os.getpid()}.json"
            temporary = target.with_suffix(".tmp")
            temporary.write_text(payload)
            temporary.replace(target)
        except Exception as error:
            logger.error("Rollout stall evidence persistence failed: %s", type(error).__name__)
        print("VERL_ROLLOUT_STALL_EVIDENCE=" + payload, flush=True)
    except Exception:
        # Evidence must never mask RolloutStallError, including broken stdout/logging.
        pass


class RolloutStallError(RuntimeError):
    """Unrecoverable sampling stall: never convert into a failed/refilled prompt."""


class StallWatch:
    """Per-sample monotonic progress clock; terminal additions reset the deadline."""

    def __init__(self, seconds, collect=None):
        self.seconds = seconds
        self.collect = collect
        self.last_progress = time.monotonic()
        self.seen_terminal = set()

    def observe(self, running, terminal, evidence):
        now = time.monotonic()
        new_terminal = terminal - self.seen_terminal
        self.seen_terminal.update(terminal)
        if new_terminal or not running:
            self.last_progress = now
        if not running or now - self.last_progress < self.seconds:
            return
        report = {
            "stage": "ReplayBuffer.sample",
            "no_progress_seconds": now - self.last_progress,
            "deadline_seconds": self.seconds,
            "running_uids": sorted(running)[:MAX_GROUPS],
            "running_count": len(running),
            "groups_truncated": len(running) > MAX_GROUPS,
        }
        try:
            report.update(evidence())
            if self.collect is not None:
                report["workers"] = self.collect(report["running_uids"])
            else:
                report["collection_error"] = "No rollout diagnostic collector configured"
        except Exception as error:
            report["collection_error"] = exception_info(error)
        finally:
            try:
                persist_evidence("replay-buffer", report)
            finally:
                raise RolloutStallError(
                    f"Rollout stalled for {now - self.last_progress:.1f}s; "
                    "evidence attempted; aborting without retry or sample replacement"
                )
