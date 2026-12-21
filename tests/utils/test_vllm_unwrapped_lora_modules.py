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

from verl.utils.vllm.utils import (  # noqa: E402
    colliding_lora_tensors,
    malformed_lora_modules,
    moe_lora_names,
    unwrapped_lora_modules,
)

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


def test_moe_layer_covers_only_names_it_loads():
    from types import SimpleNamespace

    from vllm.lora.layers import ColumnParallelLinearWithLoRA, FusedMoE3DWithLoRA, FusedMoEWithLoRA

    ex = f"{L}.mlp.experts"
    # 2 experts x (gate_proj, up_proj, down_proj), as vLLM fills packed_modules_mapping["experts"]
    loaded = [f"{ex}.{e}.{w}" for e in range(2) for w in ("gate_proj", "up_proj", "down_proj")]
    mgr = SimpleNamespace(modules={ex: object.__new__(FusedMoEWithLoRA)}, packed_modules={ex: loaded})
    names = moe_lora_names(mgr)
    assert names == set(loaded)
    assert unwrapped_lora_modules([f"{ex}.1.down_proj"], mgr.modules, {}, moe_names=names) == []
    # an unknown sub-module or an out-of-range expert id under the MoE layer is never loaded
    # experts.base_layer (3D / mixed format) is not loaded by a 2D layer
    bad = [f"{ex}.0.unknown", f"{ex}.99.gate_proj", f"{ex}.base_layer"]
    assert unwrapped_lora_modules(bad, mgr.modules, {}, moe_names=names) == sorted(bad)
    # a 3D MoE layer reads the pair experts (own name, down) + experts.base_layer (gate_up), no per-expert names
    mgr3 = SimpleNamespace(modules={ex: object.__new__(FusedMoE3DWithLoRA)}, packed_modules={ex: loaded})
    names3 = moe_lora_names(mgr3)
    assert names3 == {f"{ex}.base_layer"}
    assert unwrapped_lora_modules([ex, f"{ex}.base_layer"], mgr3.modules, {}, moe_names=names3) == []
    assert unwrapped_lora_modules([f"{ex}.0.gate_proj"], mgr3.modules, {}, moe_names=names3) == [f"{ex}.0.gate_proj"]
    # a plain linear wrapper loads only its own name
    linear = {f"{L}.linear_attn.in_proj_qkvz": object.__new__(ColumnParallelLinearWithLoRA)}
    assert unwrapped_lora_modules([f"{L}.linear_attn.in_proj_qkvz.unknown"], linear, {}) == [
        f"{L}.linear_attn.in_proj_qkvz.unknown"
    ]


def test_malformed_modules_are_reported():
    from types import SimpleNamespace as W

    import torch

    packed = {"in_proj_qkvz": ["in_proj_qkv", "in_proj_z"], "in_proj_ba": ["in_proj_b", "in_proj_a"]}
    la = f"{L}.linear_attn"
    ok = {f"{la}.in_proj_qkv": W(lora_a=1, lora_b=1), f"{la}.in_proj_z": W(lora_a=1, lora_b=1)}
    assert malformed_lora_modules(ok, packed) == []
    half = {f"{la}.in_proj_z": W(lora_a=None, lora_b=1), f"{la}.in_proj_a": W(lora_a=1, lora_b=None)}
    assert malformed_lora_modules(half, packed) == [
        f"{la}.in_proj_a: lora_B missing",
        f"{la}.in_proj_z: lora_A missing",
    ]
    # owner and its sub-module together, in either insertion order
    for names in ([f"{la}.in_proj_qkvz", f"{la}.in_proj_z"], [f"{la}.in_proj_z", f"{la}.in_proj_qkvz"]):
        loras = {n: W(lora_a=1, lora_b=1) for n in names}
        assert malformed_lora_modules(loras, packed) == [
            f"{la}.in_proj_qkvz: packed owner given together with its sub-modules ['in_proj_z']"
        ]
    # a LoRA layer over a base weight that is not 2-D (a conv kernel, as Qwen3.5 GDN conv1d [C, 1, k])
    conv = W(base_layer=W(weight=torch.zeros(6, 1, 4)))
    linear = W(base_layer=W(weight=torch.zeros(6, 4)))
    loras = {f"{la}.conv1d": W(lora_a=1, lora_b=1), f"{la}.out_proj": W(lora_a=1, lora_b=1)}
    got = malformed_lora_modules(loras, packed, {f"{la}.conv1d": conv, f"{la}.out_proj": linear})
    assert len(got) == 1 and got[0].startswith(f"{la}.conv1d: vLLM cannot apply this LoRA (base weight shape (6, 1, 4)")
    # a 3D MoE LoRA must be the complete pair experts + experts.base_layer (vLLM skips a lone half)
    from vllm.lora.layers import FusedMoE3DWithLoRA, FusedMoEWithLoRA

    ex = f"{L}.mlp.experts"
    moe3 = {ex: object.__new__(FusedMoE3DWithLoRA)}
    pair = {ex: W(lora_a=1, lora_b=1), f"{ex}.base_layer": W(lora_a=1, lora_b=1)}
    assert malformed_lora_modules(pair, {}, moe3) == []
    assert malformed_lora_modules({f"{ex}.base_layer": W(lora_a=1, lora_b=1)}, {}, moe3) == [
        f"{ex}.base_layer: 3D MoE LoRA without {ex} (down_proj)"
    ]
    assert malformed_lora_modules({ex: W(lora_a=1, lora_b=1)}, {}, moe3) == [
        f"{ex}: 3D MoE LoRA without {ex}.base_layer (gate_up_proj)"
    ]
    # a 2D MoE layer does not read its own name
    moe2 = {ex: object.__new__(FusedMoEWithLoRA)}
    assert malformed_lora_modules({ex: W(lora_a=1, lora_b=1)}, {}, moe2) == [
        f"{ex}: a 2D MoE LoRA layer loads only per-expert names ({ex}.<expert>.<proj>)"
    ]
    # a self-named packing (Qwen3-Next style ``in_proj_qkvz -> [in_proj_qkvz]``) is not a conflict
    assert (
        malformed_lora_modules({f"{la}.in_proj_qkvz": W(lora_a=1, lora_b=1)}, {"in_proj_qkvz": ["in_proj_qkvz"]}) == []
    )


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


def test_tensors_mapping_to_the_same_weight_are_reported():
    from vllm.model_executor.models.utils import WeightsMapper

    strip = WeightsMapper(orig_to_new_substr={"base_layer.": ""})  # as Qwen3.5-Audio's hf_to_vllm_mapper
    ex = "base_model.model.model.layers.0.mlp.experts"
    names = [f"{ex}.{p}lora_{ab}.weight" for p in ("", "base_layer.") for ab in "AB"]
    assert colliding_lora_tensors(names) == []
    got = colliding_lora_tensors(names, strip)
    assert len(got) == 2 and all("experts.base_layer.lora_" in g for g in got)
