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
import math
import os
import socket
import time
from datetime import datetime
from pathlib import Path
from threading import Thread
from zoneinfo import ZoneInfo

ENV = "VERL_ROLLOUT_STALL_TIMEOUT_SECONDS"
MAX_GROUPS = 16
MAX_TASKS = 64
MAX_FRAMES = 48
MAX_BYTES = 512 * 1024
WORKER_BYTES = 64 * 1024
TAG_BYTES = 16 * 1024
FAIL_CLOSED_SECONDS = 8.0
IO_SECONDS = 2.0
_OMIT = object()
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


class JsonBudget:
    """Bound the tree during construction, counting exact escaped JSON scalar bytes.

    Container punctuation is reserved before descending. No full input encoding,
    arbitrary repr(), tensor copies or unbounded collection materialization occurs.
    """

    def __init__(self, limit):
        # Reserve the final bounded_payload flag/fallback (both less than 128 bytes).
        # All other punctuation matches json.dumps' default separators exactly.
        self.remaining = max(0, limit - 128)
        self.truncated = False

    def copy(self, value, depth=0):
        if self.remaining < 16:
            self.truncated = True
            return _OMIT
        if depth >= 16:
            self.truncated = True
            value = "<depth limit>"
        if isinstance(value, dict):
            self.remaining -= 2
            result = {}
            for i, (key, item) in enumerate(value.items()):
                if i >= 64 or self.remaining < 32:
                    self.truncated = True
                    break
                key = key[:128] if isinstance(key, str) else "<non-string key>"
                encoded_key = json.dumps(key, ensure_ascii=True)
                if len(encoded_key) + 32 > self.remaining:
                    self.truncated = True
                    break
                self.remaining -= len(encoded_key) + 2 + (2 if result else 0)
                copied = self.copy(item, depth + 1)
                if copied is not _OMIT:
                    result[key] = copied
            return result
        if isinstance(value, list | tuple):
            self.remaining -= 2
            result = []
            for i, item in enumerate(value):
                if i >= 64 or self.remaining < 32:
                    self.truncated = True
                    break
                self.remaining -= 2 if result else 0
                copied = self.copy(item, depth + 1)
                if copied is not _OMIT:
                    result.append(copied)
            return result
        if isinstance(value, str):
            length = min(len(value), 1024, max(0, (self.remaining - 2) // 6))
            self.truncated |= length < len(value)
            value = value[:length]
        elif type(value) is int and value.bit_length() > 128:
            value = "<large int>"
        elif type(value) is float and not math.isfinite(value):
            value = "<non-finite float>"
        elif value is not None and type(value) not in (int, float, bool):
            value = f"<{type(value).__name__[:64]}; not read>"
        cost = len(json.dumps(value, ensure_ascii=True))
        if cost > self.remaining:
            self.truncated = True
            return _OMIT
        self.remaining -= cost
        return value

    def field(self, mapping, key, value):
        """Append a copied field, paying the same key/colon/comma bytes as copy()."""
        cost = len(json.dumps(key, ensure_ascii=True)) + 2 + (2 if mapping else 0)
        if self.remaining < cost + 16:
            self.truncated = True
            return
        self.remaining -= cost
        copied = self.copy(value)
        if copied is not _OMIT:
            mapping[key] = copied

    def append_copied(self, sequence, value):
        """Append an already charged value; container brackets must be charged first."""
        cost = 2 if sequence else 0
        if self.remaining < cost:
            self.truncated = True
            return
        self.remaining -= cost
        sequence.append(value)


def bounded_payload(value, limit=MAX_BYTES):
    """Return a JSON-ready bounded mapping before RPC/serialization."""
    budget = JsonBudget(limit)
    result = budget.copy(value)
    if not isinstance(result, dict):
        result = {"unavailable": True}
    result["truncated"] = budget.truncated or result.get("truncated", False)
    return result


def trajectory_tags(tags, running):
    """Copy only matching tags under a shared byte/entry budget, before cleanup."""
    budget = JsonBudget(TAG_BYTES)
    report = budget.copy({"items": [], "truncated": False})
    result = report["items"]
    for key, tag in tags.items():
        if key[:1024].split("_", 1)[0] not in running:
            continue
        if len(result) >= 64 or budget.remaining < 32:
            budget.truncated = True
            break
        item = budget.copy({"key": key, "tag": tag})
        if item is not _OMIT:
            budget.append_copied(result, item)
    report["truncated"] = budget.truncated
    return report


def exception_info(error):
    """Read bounded existing args/traceback; never call task result APIs or exception __str__."""
    frames, tb = [], error.__traceback__
    for _ in range(16):
        if tb is None:
            break
        code = tb.tb_frame.f_code
        frames.append(f"{code.co_filename[:512]}:{tb.tb_lineno}:{code.co_name[:128]}")
        tb = tb.tb_next
    message = error.args[0][:1024] if error.args and isinstance(error.args[0], str) else "<not formatted>"
    return bounded_payload({"type": type(error).__name__, "message": message, "traceback": frames}, 4096)


def task_snapshot(task, budget=None):
    """Inspect suspended tasks without consuming exceptions or _log_traceback.

    Private CPython wait/gather links are read-only and optional. A shared budget
    limits construction across every task, frame and worker group.
    """
    if budget is None:
        budget = JsonBudget(24 * 1024)
    report = budget.copy({"tasks": [], "truncated": False})
    if report is _OMIT:
        return {"tasks": [], "truncated": True}  # Covered by the caller's envelope reserve.
    records, queue, seen = report["tasks"], [task], set()
    frames_left = MAX_FRAMES
    while queue and len(records) < MAX_TASKS and len(seen) < MAX_TASKS * 2 and budget.remaining >= 256:
        current = queue.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        if not isinstance(current, asyncio.Task):
            queue.extend(itertools.islice(getattr(current, "_children", ()), MAX_TASKS))
            continue
        record = budget.copy(
            {"name": current.get_name(), "done": current.done(), "cancelled": current.cancelled(), "frames": []}
        )
        if record is _OMIT:
            break
        coro = current.get_coro()
        for _ in range(frames_left):
            if budget.remaining < 256:
                budget.truncated = True
                break
            frame = getattr(coro, "cr_frame", None) or getattr(coro, "gi_frame", None)
            if frame is None:
                break
            local = frame.f_locals
            if isinstance(local.get("task"), asyncio.Task):
                queue.append(local["task"])
            info = {
                "file": frame.f_code.co_filename,
                "line": frame.f_lineno,
                "stage": frame.f_code.co_name,
                "metadata": metadata(local),
            }
            # Copy one field at a time; do not build a multi-frame metadata tree first.
            info = budget.copy(info)
            if info is _OMIT:
                break
            for name in ("prompt", "kwargs", "row", "trajectory"):
                if isinstance(local.get(name), dict) and budget.remaining >= 256:
                    budget.field(info, name, metadata(local[name]))
            budget.append_copied(record["frames"], info)
            frames_left -= 1
            coro = getattr(coro, "cr_await", None) or getattr(coro, "gi_yieldfrom", None)
        waiter = getattr(current, "_fut_waiter", None)
        if waiter is not None:
            queue.append(waiter)
        budget.append_copied(records, record)
    report["truncated"] = budget.truncated or bool(queue) or frames_left == 0
    return report


def run_bounded(function, seconds):
    """Run diagnostics only on a daemon; a blocked RPC/filesystem/stdout cannot hold the caller."""

    def run():
        try:
            function()
        except Exception:
            pass

    worker = Thread(target=run, daemon=True, name="rollout-stall-evidence")
    worker.start()
    worker.join(timeout=seconds)
    return not worker.is_alive()


def persist_evidence(kind, evidence):
    """Bound construction before encoding; cap filesystem and stdout wall time together."""

    def write():
        report = bounded_payload(
            {
                "kind": kind,
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "observed_at": datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M:%S %Z"),
                **evidence,
            }
        )
        payload = json.dumps(report, ensure_ascii=True)
        try:
            directory = Path(os.environ.get("VERL_ROLLOUT_STALL_DIAG_DIR", "/tmp/verl-rollout-stall"))
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / f"{kind}-{os.getpid()}.json"
            temporary = target.with_suffix(".tmp")
            temporary.write_text(payload)
            temporary.replace(target)
        except Exception:
            pass  # Still attempt stdout; never block on a secondary logger handler.
        print("VERL_ROLLOUT_STALL_EVIDENCE=" + payload, flush=True)

    return run_bounded(write, IO_SECONDS)


class RolloutStallError(RuntimeError):
    """Unrecoverable sampling stall: never convert into a failed/refilled prompt."""


class StallWatch:
    """Per-sample monotonic progress clock; terminal additions reset the deadline."""

    def __init__(self, seconds, collect=None):
        self.seconds = seconds
        self.collect = collect
        self.last_progress = time.monotonic()
        self.previous_terminal = set()
        self.previous_running = set()
        self.previous_pending = set()

    def observe(self, running, terminal, evidence, pending=()):
        now = time.monotonic()
        pending = set(pending)
        progress = (
            terminal - self.previous_terminal or running - self.previous_running or self.previous_pending - pending
        )
        self.previous_terminal = set(terminal)
        self.previous_running = set(running)
        self.previous_pending = pending
        if progress or not running:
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

        def diagnose():
            try:
                report.update(bounded_payload(evidence(), 32 * 1024))
                if self.collect is not None:
                    report["workers"] = self.collect(report["running_uids"])
                else:
                    report["collection_error"] = "No rollout diagnostic collector configured"
            except Exception as error:
                report["collection_error"] = exception_info(error)
            finally:
                persist_evidence("replay-buffer", bounded_payload(report))

        try:
            run_bounded(diagnose, FAIL_CLOSED_SECONDS)
        finally:
            raise RolloutStallError(
                f"Rollout stalled for {now - self.last_progress:.1f}s; "
                "evidence attempted; aborting without retry or sample replacement"
            )
