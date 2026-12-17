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
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.utils import tensordict_utils as tu
from verl.workers import engine_workers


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


def test_fused_matches_separate_calls_with_input_dependent_log_probs():
    class Actor:
        def infer_batch(self, data):
            no_lora = tu.pop(data, key="no_lora_adapter", default=False)
            logits = data["input_ids"].float() * (0.25 if no_lora else 0.75)
            probs = logits.log_softmax(-1)
            output = {"log_probs": probs}
            if tu.get(data, key="calculate_entropy", default=False):
                output["entropy"] = -probs.exp() * probs
            return TensorDict(output, batch_size=data.batch_size)

    worker = SimpleNamespace(actor=Actor())
    data = TensorDict({"input_ids": torch.arange(20).reshape(4, 5)}, batch_size=[4])
    tu.assign_non_tensor(data, calculate_entropy=True, compute_loss=False)
    separate = _unwrap(engine_workers.ActorRolloutRefWorker.compute_log_prob)
    old = separate(worker, data.clone())
    ref_data = data.clone()
    tu.assign_non_tensor(ref_data, calculate_entropy=False, no_lora_adapter=True)
    ref = separate(worker, ref_data)
    fused = _unwrap(engine_workers.ActorRolloutRefWorker.compute_log_prob_and_ref)(worker, data.clone())
    torch.testing.assert_close(fused["log_probs"], old["log_probs"], rtol=0, atol=0)
    torch.testing.assert_close(fused["entropy"], old["entropy"], rtol=0, atol=0)
    torch.testing.assert_close(fused["ref_log_probs"], ref["log_probs"], rtol=0, atol=0)


@pytest.mark.parametrize("enabled", [None, "0", "1"])
@pytest.mark.parametrize(
    "reference,ref_in_actor,bypass",
    [(True, True, False), (False, True, False), (True, False, False), (True, True, True)],
)
def test_fusion_requires_opt_in_and_lora_reference(monkeypatch, enabled, reference, ref_in_actor, bypass):
    if enabled is None:
        monkeypatch.delenv("VERL_FUSE_OLD_LOG_PROB_REF", raising=False)
    else:
        monkeypatch.setenv("VERL_FUSE_OLD_LOG_PROB_REF", enabled)
    trainer = SimpleNamespace(
        use_reference_policy=reference,
        ref_in_actor=ref_in_actor,
        config=OmegaConf.create({"algorithm": {"rollout_correction": {"bypass_mode": bypass}}}),
    )
    assert PPOTrainer._fuse_old_log_prob_and_ref(trainer) == (
        enabled == "1" and reference and ref_in_actor and not bypass
    )
