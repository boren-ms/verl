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
"""The CUDA IPC weight buffer must not come from expandable segments."""

import pytest

from verl.utils import device as device_utils
from verl.workers.rollout.vllm_rollout import bucketed_weight_transfer as bwt


@pytest.fixture
def allocator(monkeypatch):
    applied = []
    monkeypatch.setattr(device_utils, "_expandable_segments", None)
    monkeypatch.setattr(
        device_utils, "get_platform", lambda: type("P", (), {"set_allocator_settings": staticmethod(applied.append)})
    )
    allocations = []

    def empty(size, dtype, device):
        allocations.append(device_utils.expandable_segments_enabled())
        return ("buffer", size, device)

    monkeypatch.setattr(bwt.torch, "empty", empty)
    return applied, allocations


def test_disables_expandable_segments_only_around_the_allocation(monkeypatch, allocator):
    applied, allocations = allocator
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)

    assert bwt.allocate_ipc_buffer(8, "cuda:0") == ("buffer", 8, "cuda:0")
    assert allocations == [False]
    assert applied == ["expandable_segments:False", "expandable_segments:True"]
    assert device_utils.expandable_segments_enabled()


def test_leaves_allocator_alone_when_already_disabled(monkeypatch, allocator):
    applied, allocations = allocator
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    device_utils.set_expandable_segments(False)  # e.g. hybrid engine during update_weights
    applied.clear()

    bwt.allocate_ipc_buffer(8, "cuda:0")
    assert allocations == [False]
    assert applied == []
    assert not device_utils.expandable_segments_enabled()


def test_env_without_expandable_segments(monkeypatch, allocator):
    applied, allocations = allocator
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:512")

    bwt.allocate_ipc_buffer(8, "cuda:0")
    assert applied == [] and allocations == [False]
