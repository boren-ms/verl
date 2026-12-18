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
"""``model.freeze_modules``: freeze parameters by name for full-parameter training."""

import pytest
import torch
from torch import nn

from verl.workers.engine.fsdp.transformer_impl import freeze_parameters


class _AudioLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(10, 4)
        self.model.embed_tokens_extend = nn.Module()
        self.model.embed_tokens_extend.encoder = nn.Linear(4, 4)
        self.model.embed_tokens_extend.audio_projection = nn.Linear(4, 4)
        self.model.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(2)])
        self.mtp = nn.Linear(4, 4)
        self.lm_head = nn.Linear(4, 10, bias=False)


def test_freeze_encoder_and_mtp_keeps_decoder_trainable():
    module = _AudioLM()
    counts = freeze_parameters(module, [r"model\.embed_tokens_extend\.", r"mtp\."])
    frozen = {name for name, p in module.named_parameters() if not p.requires_grad}
    assert frozen == {
        "model.embed_tokens_extend.encoder.weight",
        "model.embed_tokens_extend.encoder.bias",
        "model.embed_tokens_extend.audio_projection.weight",
        "model.embed_tokens_extend.audio_projection.bias",
        "mtp.weight",
        "mtp.bias",
    }
    assert counts == {"frozen": 3 * (16 + 4), "trainable": 40 + 2 * (16 + 4) + 40}

    # A training step leaves the frozen parameters unchanged and updates the rest.
    before = {name: p.detach().clone() for name, p in module.named_parameters()}
    optimizer = torch.optim.AdamW(module.parameters(), lr=0.1)
    x = module.model.embed_tokens(torch.tensor([1, 2]))
    x = module.model.embed_tokens_extend.audio_projection(module.model.embed_tokens_extend.encoder(x))
    for layer in module.model.layers:
        x = layer(x)
    (module.lm_head(x).sum() + module.mtp(x).sum()).backward()
    optimizer.step()
    for name, p in module.named_parameters():
        assert torch.equal(p, before[name]) == (name in frozen), name


def test_freeze_patterns_must_match():
    with pytest.raises(ValueError, match="matched no parameters"):
        freeze_parameters(_AudioLM(), [r"model\.vision_tower\."])
    with pytest.raises(ValueError, match="every parameter"):
        freeze_parameters(_AudioLM(), [r".*"])
