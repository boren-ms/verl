# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""Opt-in phase timing for the trainer -> rollout weight sync.

Set ``VERL_WEIGHT_SYNC_TIMING`` (any non-empty value) to print one
``[weight_sync_timing] <where> {...}`` JSON line per sync from each instrumented
process. Disabled, every helper is a cheap no-op.
"""

import json
import os
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

ENABLED = bool(os.environ.get("VERL_WEIGHT_SYNC_TIMING"))


class SyncTimer:
    """Accumulates named phase durations (seconds) and prints them once."""

    def __init__(self, where: str):
        self.where = where
        self.phases: dict[str, float] = {}
        self._start = time.perf_counter()

    def add(self, name: str, seconds: float) -> None:
        self.phases[name] = self.phases.get(name, 0.0) + seconds

    @contextmanager
    def phase(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - start)

    def timed_iter(self, iterable: Iterable, name: str) -> Iterator:
        """Yield from ``iterable``, charging only the time spent producing items to ``name``."""
        iterator = iter(iterable)
        while True:
            start = time.perf_counter()
            try:
                item = next(iterator)
            except StopIteration:
                self.add(name, time.perf_counter() - start)
                return
            self.add(name, time.perf_counter() - start)
            yield item

    def emit(self, **extra) -> None:
        if not ENABLED:
            return
        record = {k: round(v, 4) for k, v in self.phases.items()}
        record["total"] = round(time.perf_counter() - self._start, 4)
        record.update(extra)
        print(f"[weight_sync_timing] {self.where} {json.dumps(record)}", flush=True)
