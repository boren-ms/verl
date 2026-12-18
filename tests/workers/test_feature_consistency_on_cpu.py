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
"""FSDPEngineWithLMHead feature-consistency loss (``FSDPEngineConfig.feature_consistency``).

A tiny "audio LM" stands in for the speech model: an ``encoder`` submodule that
returns ``(features, mask[B, 1, T])`` like the Conformer encoder, followed by a
head. The engine must hook the encoder output of the real forward, compare it
with a frozen copy on the paired input, add ``coef * loss`` to the training loss
with seq-mean-token-mean normalisation, and never pass the paired inputs to the
model.
"""

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from tensordict import TensorDict

from verl.utils import tensordict_utils as tu
from verl.utils.model import extract_multi_modal_inputs
from verl.workers.engine.fsdp import transformer_impl
from verl.workers.engine.fsdp.feature_consistency import FeatureConsistency
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

MEL, DIM, VOCAB = 4, 6, 8
OPTIONS = {
    "coef": 2.0,
    "module": "embed.encoder",
    "builder": "copy:deepcopy",
    "inputs": ["clean_input_audio_embeds", "clean_audio_attention_mask"],
}


class _Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(MEL, DIM)

    def forward(self, features, mask):
        return torch.tanh(self.linear(features)), mask.bool().unsqueeze(1)


class _Embed(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = _Encoder()


class _AudioLM(torch.nn.Module):
    """No ``**kwargs``: a leaked paired input would raise TypeError."""

    def __init__(self):
        super().__init__()
        self.embed = _Embed()
        self.head = torch.nn.Linear(DIM, VOCAB)

    def forward(self, input_ids=None, input_audio_embeds=None, audio_attention_mask=None, use_cache=False):
        features, _ = self.embed.encoder(input_audio_embeds, audio_attention_mask)
        return SimpleNamespace(logits=self.head(features).mean(1))


def _engine(options=OPTIONS, frozen=None):
    eng = object.__new__(FSDPEngineWithLMHead)
    eng._autocast_dtype = torch.float32
    eng._is_offload_param = True
    eng.module = _AudioLM()
    eng.model_config = SimpleNamespace(local_path="unused")
    eng.feature_consistency = FeatureConsistency(options)
    # The frozen target is the initial encoder (what the builder loads from the checkpoint).
    eng.feature_consistency.frozen = frozen if frozen is not None else copy.deepcopy(eng.module.embed.encoder)
    eng.feature_consistency.frozen.requires_grad_(False)
    eng.prepare_model_inputs = lambda micro_batch: (
        {"input_ids": micro_batch["input_ids"], **extract_multi_modal_inputs(eng.rows)},
        {},
    )
    eng.prepare_model_outputs = lambda output, output_args, micro_batch, logits_processor_func: {
        "log_probs": output.logits.sum(-1)
    }
    eng.get_data_parallel_group = lambda: None
    return eng


def _batch(eng, noisy, clean, lengths, clean_lengths=None, dp_size=1, global_batch_size=None):
    clean_lengths = clean_lengths or lengths
    rows = []
    for index, (length, clean_length) in enumerate(zip(lengths, clean_lengths, strict=True)):
        rows.append(
            {
                "input_audio_embeds": noisy[index : index + 1, :length],
                "audio_attention_mask": torch.ones(1, length, dtype=torch.bool),
                "clean_input_audio_embeds": clean[index : index + 1, :clean_length],
                "clean_audio_attention_mask": torch.ones(1, clean_length, dtype=torch.bool),
            }
        )
    eng.rows = rows
    batch = TensorDict({"input_ids": torch.zeros(len(lengths), 3, dtype=torch.long)}, batch_size=[len(lengths)])
    tu.assign_non_tensor(
        batch,
        dp_size=dp_size,
        global_batch_size=global_batch_size if global_batch_size is not None else len(lengths),
    )
    return batch


def _loss_fn(model_output, data, dp_group=None):
    return model_output["log_probs"].sum() * 0.0 + 1.0, {"actor/pg_loss": 1.0}


def _expected(encoder, frozen, noisy, clean, lengths, clean_lengths, dp_size, global_batch_size):
    total = 0.0
    for index, (length, clean_length) in enumerate(zip(lengths, clean_lengths, strict=True)):
        size = min(length, clean_length)
        mask = torch.ones(1, size, dtype=torch.bool)
        a, _ = encoder(noisy[index : index + 1, :size], mask)
        b, _ = frozen(clean[index : index + 1, :size], mask)
        total += (1 - F.cosine_similarity(a, b, dim=-1)).mean()
    return total / global_batch_size * dp_size


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(transformer_impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(transformer_impl, "get_device_name", lambda: "cpu")


def test_options_are_validated():
    for bad in (-1.0, True, float("inf"), "1", None):
        with pytest.raises(ValueError, match="coef"):
            FeatureConsistency({**OPTIONS, "coef": bad})
    with pytest.raises(ValueError, match="Unknown"):
        FeatureConsistency({**OPTIONS, "weight": 1.0})
    with pytest.raises(ValueError, match="inputs"):
        FeatureConsistency({**OPTIONS, "inputs": []})
    with pytest.raises(ValueError, match="module"):
        FeatureConsistency({**OPTIONS, "module": ""})
    feature = FeatureConsistency({**OPTIONS, "builder": "no_colon"})
    with pytest.raises(ValueError, match="builder"):
        feature.build_frozen("x", "cpu", torch.float32)


def test_builder_is_called_once_and_frozen():
    calls = []

    def builder(path, device, dtype):
        calls.append((path, device, dtype))
        return torch.nn.Linear(2, 2)

    import sys
    import types

    module = types.ModuleType("_fc_builder_for_test")
    module.build = builder
    sys.modules[module.__name__] = module
    try:
        feature = FeatureConsistency({**OPTIONS, "builder": "_fc_builder_for_test:build"})
        frozen = feature.build_frozen("/ckpt", "cpu", torch.bfloat16)
        assert feature.build_frozen("/ckpt", "cpu", torch.bfloat16) is frozen
    finally:
        del sys.modules[module.__name__]
    assert calls == [("/ckpt", "cpu", torch.bfloat16)]
    assert not frozen.training and not any(p.requires_grad for p in frozen.parameters())


def test_pop_inputs():
    feature = FeatureConsistency(OPTIONS)
    inputs = {"a": 1}
    assert feature.pop_inputs(inputs) is None and inputs == {"a": 1}
    inputs = {"a": 1, "clean_input_audio_embeds": 2, "clean_audio_attention_mask": 3}
    assert feature.pop_inputs(inputs) == [2, 3] and inputs == {"a": 1}
    with pytest.raises(ValueError, match="lacks"):
        feature.pop_inputs({"clean_input_audio_embeds": 2})


def test_paired_audio_keys_are_padded_like_audio():
    rows = [
        {
            "clean_input_audio_embeds": torch.ones(1, 3, MEL),
            "clean_audio_attention_mask": torch.ones(1, 3, dtype=torch.bool),
        },
        {
            "clean_input_audio_embeds": torch.ones(1, 5, MEL),
            "clean_audio_attention_mask": torch.ones(1, 5, dtype=torch.bool),
        },
    ]
    merged = extract_multi_modal_inputs(rows)
    assert merged["clean_input_audio_embeds"].shape == (2, 5, MEL)
    assert merged["clean_audio_attention_mask"].tolist() == [[True] * 3 + [False] * 2, [True] * 5]
    assert merged["clean_input_audio_embeds"][0, 3:].abs().sum() == 0


def test_training_adds_coef_times_feature_loss_and_trains_the_encoder():
    torch.manual_seed(0)
    eng = _engine()
    initial = copy.deepcopy(eng.module.embed.encoder)
    noisy, clean = torch.randn(2, 5, MEL), torch.randn(2, 5, MEL)
    lengths = [5, 3]
    batch = _batch(eng, noisy, clean, lengths, dp_size=4, global_batch_size=8)

    loss, output = FSDPEngineWithLMHead.forward_step(eng, batch, _loss_fn, forward_only=False)

    expected = _expected(eng.module.embed.encoder, initial, noisy, clean, lengths, lengths, 4, 8)
    assert torch.allclose(loss, 1.0 + 2.0 * expected, atol=1e-6)
    metrics = output["metrics"]
    assert metrics["actor/feature_loss"].values[0] == pytest.approx(expected.item(), abs=1e-6)
    assert metrics["actor/feature_coef"] == 2.0 and metrics["actor/pg_loss"] == 1.0
    assert metrics["actor/feature_length_mismatch"].values[0] == 0
    loss.backward()
    assert eng.module.embed.encoder.linear.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in eng.feature_consistency.frozen.parameters())
    assert not eng.module.embed.encoder._forward_hooks, "the capture hook must be removed after the forward"


def test_identical_audio_and_weights_give_zero_feature_loss():
    torch.manual_seed(1)
    eng = _engine()
    noisy = torch.randn(2, 4, MEL)
    loss, output = FSDPEngineWithLMHead.forward_step(eng, _batch(eng, noisy, noisy.clone(), [4, 2]), _loss_fn, False)
    assert abs(output["metrics"]["actor/feature_loss"].values[0]) < 1e-6
    assert torch.allclose(loss, torch.tensor(1.0), atol=1e-6)


def test_padding_frames_are_ignored_and_lengths_are_truncated():
    torch.manual_seed(2)
    eng = _engine()
    initial = copy.deepcopy(eng.module.embed.encoder)
    noisy, clean = torch.randn(2, 6, MEL), torch.randn(2, 6, MEL)
    # Clean of utterance 0 is one frame longer; utterance 1 is padded in the batch.
    batch = _batch(eng, noisy, clean, [5, 2], clean_lengths=[6, 2])
    _, output = FSDPEngineWithLMHead.forward_step(eng, batch, _loss_fn, False)
    expected = _expected(eng.module.embed.encoder, initial, noisy, clean, [5, 2], [6, 2], 1, 2)
    assert output["metrics"]["actor/feature_loss"].values[0] == pytest.approx(expected.item(), abs=1e-6)
    assert output["metrics"]["actor/feature_length_mismatch"].values[0] == 0.5


def test_zero_coef_logs_without_changing_the_loss():
    torch.manual_seed(3)
    eng = _engine({**OPTIONS, "coef": 0.0})
    noisy, clean = torch.randn(1, 4, MEL), torch.randn(1, 4, MEL)
    loss, output = FSDPEngineWithLMHead.forward_step(eng, _batch(eng, noisy, clean, [4]), _loss_fn, False)
    assert output["metrics"]["actor/feature_loss"].values[0] > 0
    assert torch.allclose(loss, torch.tensor(1.0))


def test_forward_only_drops_paired_inputs_without_a_loss():
    eng = _engine()
    noisy = torch.randn(1, 4, MEL)
    batch = _batch(eng, noisy, noisy, [4])
    # Would raise TypeError inside the model if the paired inputs reached it.
    with torch.no_grad():
        _, output = FSDPEngineWithLMHead.forward_step(eng, batch, None, forward_only=True)
    assert output["metrics"] == {}
    assert not eng.module.embed.encoder._forward_hooks


def test_frozen_trained_module_is_an_error():
    eng = _engine()
    eng.module.embed.encoder.requires_grad_(False)
    noisy = torch.randn(1, 4, MEL)
    with pytest.raises(RuntimeError, match="no gradient"):
        FSDPEngineWithLMHead.forward_step(eng, _batch(eng, noisy, noisy, [4]), _loss_fn, False)


def test_module_name_must_be_unique():
    eng = _engine({**OPTIONS, "module": "linear"})  # suffix match: only embed.encoder.linear
    assert eng.feature_consistency.find_target(eng.module) is eng.module.embed.encoder.linear
    eng = _engine({**OPTIONS, "module": "missing"})
    with pytest.raises(ValueError, match="matches 0"):
        eng.feature_consistency.find_target(eng.module)


def _move_log(eng, monkeypatch):
    moves = []
    frozen = eng.feature_consistency.frozen
    original = frozen.to

    def to(*args, **kwargs):
        moves.append(args[0] if args else kwargs.get("device"))
        return original(*args, **kwargs)

    monkeypatch.setattr(frozen, "to", to)
    return moves


def test_padding_rows_without_audio_add_nothing(monkeypatch):
    """V1 batch balancing pads with text-only rows (empty multi_modal_inputs) that can share a micro-batch."""
    torch.manual_seed(4)
    eng = _engine()
    initial = copy.deepcopy(eng.module.embed.encoder)
    noisy, clean = torch.randn(1, 4, MEL), torch.randn(1, 4, MEL)
    batch = _batch(eng, noisy, clean, [4], global_batch_size=2)
    eng.rows = [*eng.rows, {}]  # the padding row
    batch = TensorDict({"input_ids": torch.zeros(2, 3, dtype=torch.long)}, batch_size=[2])
    tu.assign_non_tensor(batch, dp_size=1, global_batch_size=2)

    loss, output = FSDPEngineWithLMHead.forward_step(eng, batch, _loss_fn, False)

    expected = _expected(eng.module.embed.encoder, initial, noisy, clean, [4], [4], 1, 2)
    assert output["metrics"]["actor/feature_loss"].values[0] == pytest.approx(expected.item(), abs=1e-6)
    assert torch.allclose(loss, 1.0 + 2.0 * expected, atol=1e-6)


def test_more_feature_rows_than_sequences_is_an_error():
    eng = _engine()
    noisy = torch.randn(2, 4, MEL)
    batch = _batch(eng, noisy, noisy, [4, 4])
    batch = TensorDict({"input_ids": torch.zeros(1, 3, dtype=torch.long)}, batch_size=[1])
    tu.assign_non_tensor(batch, dp_size=1, global_batch_size=1)
    with pytest.raises(ValueError, match="paired rows"):
        FSDPEngineWithLMHead.forward_step(eng, batch, _loss_fn, False)


@pytest.mark.parametrize(
    ("param_offload", "fsdp2_policy", "released"),
    [(True, False, True), (False, True, True), (False, False, False)],
)
def test_frozen_copy_leaves_the_gpu_when_the_actor_is_offloaded(monkeypatch, param_offload, fsdp2_policy, released):
    eng = _engine()
    eng._is_offload_param = param_offload
    eng._uses_fsdp2_cpu_offload_policy = fsdp2_policy
    moves = _move_log(eng, monkeypatch)
    noisy = torch.randn(1, 4, MEL)
    FSDPEngineWithLMHead.forward_step(eng, _batch(eng, noisy, noisy, [4]), _loss_fn, False)
    assert moves == (["cpu", "cpu"] if released else ["cpu"])
