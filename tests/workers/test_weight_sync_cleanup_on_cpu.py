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
"""Exercise the weight-sync cleanup knob against the unchanged allocator cleanup loop."""

from unittest.mock import Mock

import pytest

from verl.utils import memory_utils
from verl.workers.engine_workers import _sync_empty_cache_kwargs


@pytest.mark.parametrize("retries,expected", [(None, 3), ("1", 1)])
def test_weight_sync_cleanup_keeps_gc_and_changes_only_round_count(monkeypatch, retries, expected):
    if retries is None:
        monkeypatch.delenv("VERL_WEIGHT_SYNC_EMPTY_CACHE_RETRIES", raising=False)
    else:
        monkeypatch.setenv("VERL_WEIGHT_SYNC_EMPTY_CACHE_RETRIES", retries)
    device = Mock()
    device.is_available.return_value = True
    device.memory_reserved.side_effect = [4 * 1024**3, 2 * 1024**3] * 3
    device.memory_allocated.return_value = 1024**3
    collect = Mock()
    monkeypatch.setattr(memory_utils, "get_torch_device", lambda: device)
    monkeypatch.setattr(memory_utils.gc, "collect", collect)
    memory_utils.aggressive_empty_cache(force_sync=True, **_sync_empty_cache_kwargs())
    assert collect.call_count == device.empty_cache.call_count == device.synchronize.call_count == expected


def test_other_cleanup_callers_keep_default_retries(monkeypatch):
    monkeypatch.setenv("VERL_WEIGHT_SYNC_EMPTY_CACHE_RETRIES", "1")
    device = Mock()
    device.is_available.return_value = True
    device.memory_reserved.side_effect = [4 * 1024**3, 2 * 1024**3] * 3
    device.memory_allocated.return_value = 1024**3
    monkeypatch.setattr(memory_utils, "get_torch_device", lambda: device)
    monkeypatch.setattr(memory_utils.gc, "collect", Mock())
    memory_utils.aggressive_empty_cache()
    assert device.empty_cache.call_count == 3
