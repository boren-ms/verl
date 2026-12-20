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
"""Strict check that every tensor-LoRA adapter module has a vLLM LoRA layer to load into."""

import pytest

pytest.importorskip("vllm")

from verl.utils.vllm.utils import unwrapped_lora_modules  # noqa: E402

PACKED = {"qkv_proj": ["q_proj", "k_proj", "v_proj"], "gate_up_proj": ["gate_proj", "up_proj"]}
L = "language_model.model.layers.0"
WRAPPED = [f"{L}.self_attn.qkv_proj", f"{L}.self_attn.o_proj", f"{L}.mlp.gate_up_proj", f"{L}.mlp.down_proj"]


def test_packed_and_plain_modules_are_covered():
    adapter = [f"{L}.self_attn.{x}" for x in ("q_proj", "k_proj", "v_proj", "o_proj")]
    adapter += [f"{L}.mlp.{x}" for x in ("gate_proj", "up_proj", "down_proj")]
    assert unwrapped_lora_modules(adapter, WRAPPED, PACKED) == []


def test_module_without_a_lora_layer_is_reported():
    # e.g. a Qwen3.5 linear-attention in_proj_qkv excluded from LoRA wrapping, or a missing packed mapping
    adapter = [f"{L}.self_attn.q_proj", f"{L}.linear_attn.in_proj_qkv", f"{L}.mlp.up_proj"]
    assert unwrapped_lora_modules(adapter, WRAPPED, {}) == sorted(
        [f"{L}.self_attn.q_proj", f"{L}.linear_attn.in_proj_qkv", f"{L}.mlp.up_proj"]
    )
    assert unwrapped_lora_modules(adapter, WRAPPED, PACKED) == [f"{L}.linear_attn.in_proj_qkv"]


def test_wrapped_ancestor_covers_expert_modules():
    wrapped = [f"{L}.mlp.experts"]
    assert unwrapped_lora_modules([f"{L}.mlp.experts.3.gate_proj"], wrapped, {}) == []


def test_layers_on_another_pipeline_rank_are_not_reported():
    import torch.nn as nn
    from vllm.model_executor.models.utils import PPMissingLayer

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.qkv_proj = nn.Linear(2, 2)

    # this rank owns layer 0; layer 1 and lm_head live on another PP rank
    model = nn.Module()
    model.language_model = nn.Module()
    model.language_model.model = nn.Module()
    model.language_model.model.layers = nn.ModuleList([Layer(), PPMissingLayer()])
    model.language_model.lm_head = PPMissingLayer()
    wrapped = ["language_model.model.layers.0.self_attn.qkv_proj"]
    other_rank = [f"language_model.model.layers.1.self_attn.{x}" for x in ("q_proj", "k_proj", "v_proj")]
    adapter = ["language_model.model.layers.0.self_attn.q_proj", *other_rank, "language_model.lm_head"]
    assert unwrapped_lora_modules(adapter, wrapped, PACKED, model=model) == []
    # without the model the other rank's layers look unwrapped
    assert unwrapped_lora_modules(adapter, wrapped, PACKED) == sorted([*other_rank, "language_model.lm_head"])
    # a module that is absent on this rank's own layer is still reported
    own_bad = "language_model.model.layers.0.linear_attn.in_proj_qkv"
    assert unwrapped_lora_modules([own_bad], wrapped, PACKED, model=model) == [own_bad]
