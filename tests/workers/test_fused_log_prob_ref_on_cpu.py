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
import inspect

import pytest
import torch
from tensordict import TensorDict

engine_workers = pytest.importorskip("verl.workers.engine_workers")
from verl.utils import tensordict_utils as tu  # noqa: E402


class _FakeActor:
    """Records the flags each infer_batch call sees, the way TrainingWorker.infer_batch reads them."""

    def __init__(self):
        self.calls = []

    def infer_batch(self, data):
        no_lora = tu.pop(data, key="no_lora_adapter", default=False)
        entropy = tu.get(data, key="calculate_entropy", default=False)
        self.calls.append((bool(entropy), bool(no_lora)))
        base = torch.full((data.batch_size[0], 3), 2.0 if no_lora else 1.0)
        out = {"log_probs": base}
        if entropy:
            out["entropy"] = base + 10
        return TensorDict(out, batch_size=data.batch_size)


def _unwrap(fn):
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


def test_fused_call_runs_policy_then_reference_pass():
    fn = _unwrap(engine_workers.ActorRolloutRefWorker.compute_log_prob_and_ref)
    assert "data" in inspect.signature(fn).parameters

    worker = type("W", (), {})()
    worker.actor = _FakeActor()
    data = TensorDict({"input_ids": torch.zeros(4, 5, dtype=torch.long)}, batch_size=[4])
    tu.assign_non_tensor(data, calculate_entropy=True, compute_loss=False)

    out = fn(worker, data)

    assert worker.actor.calls == [(True, False), (False, True)]
    torch.testing.assert_close(out["log_probs"], torch.ones(4, 3))
    torch.testing.assert_close(out["entropy"], torch.full((4, 3), 11.0))
    torch.testing.assert_close(out["ref_log_probs"], torch.full((4, 3), 2.0))
