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
"""model.trainable_params: full-parameter training of a named subset (FSDP engine)."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from verl.workers.engine.fsdp.transformer_impl import FSDPEngine


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(4, 2)
        self.model.loop_layers = nn.ModuleList([nn.Linear(2, 2) for _ in range(2)])
        self.audio_encoder = nn.Linear(2, 2)
        self.lm_head = nn.Linear(2, 4, bias=False)


def _freeze(patterns):
    module = _Model()
    fake = SimpleNamespace(model_config=SimpleNamespace(trainable_params=patterns), rank=0)
    FSDPEngine._freeze_untrainable(fake, module)
    return module


def test_only_matching_parameters_train():
    module = _freeze(["model.loop_layers."])
    trainable = sorted(name for name, p in module.named_parameters() if p.requires_grad)
    assert trainable == [f"model.loop_layers.{i}.{kind}" for i in range(2) for kind in ("bias", "weight")]


def test_no_match_is_an_error():
    with pytest.raises(ValueError, match="matched no parameter"):
        _freeze(["model.layers."])



def _tiny_llama():
    transformers = pytest.importorskip("transformers")
    config = transformers.LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2
    )
    return transformers.LlamaForCausalLM(config).to(torch.bfloat16)

def _lora_engine(extra_trainable=None):
    lora = {"extra_trainable": extra_trainable} if extra_trainable else {}
    model_config = SimpleNamespace(
        lora_rank=2,
        lora_alpha=4,
        target_modules=["q_proj"],
        target_parameters=None,
        exclude_modules=None,
        lora=lora,
        lora_adapter_path=None,
    )
    return SimpleNamespace(model_config=model_config)


@pytest.mark.parametrize("extra_trainable", [None, ["o_proj.weight"]])
def test_new_lora_adapters_match_the_base_dtype(extra_trainable):
    pytest.importorskip("peft")
    module = FSDPEngine._build_lora_module(_lora_engine(extra_trainable), _tiny_llama())
    trainable = [p for p in module.parameters() if p.requires_grad]
    assert trainable and {p.dtype for p in module.parameters()} == {torch.bfloat16}
