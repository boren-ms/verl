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

import pytest
import torch
from torch import nn

from verl.workers.config.optimizer import (
    FSDPOptimizerConfig,
    build_optimizer,
    optimizer_param_group_specs,
    split_param_groups,
)
from verl.workers.engine_workers import lora_base_resync_due

ENCODER = {"pattern": r"embed_tokens_extend\.(encoder|audio_projection)\.", "lr": 2.4e-7}


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens_extend = nn.Module()
        self.embed_tokens_extend.encoder = nn.Linear(2, 2)
        self.embed_tokens_extend.audio_projection = nn.Linear(2, 2)
        self.lora_A = nn.Linear(2, 2)
        self.frozen = nn.Linear(2, 2).requires_grad_(False)


def test_split_param_groups_assigns_lr_by_pattern_and_skips_frozen():
    model = Toy()
    groups = split_param_groups(model.named_parameters(), [ENCODER], 2.4e-6)
    assert [g["lr"] for g in groups] == [2.4e-6, 2.4e-7]
    assert len(groups[0]["params"]) == 2  # lora_A weight + bias; frozen layer excluded
    assert len(groups[1]["params"]) == 4


def test_split_param_groups_rejects_unmatched_pattern():
    with pytest.raises(AssertionError):
        split_param_groups(Toy().named_parameters(), [{"pattern": "nothing", "lr": 1.0}], 1.0)


def test_build_optimizer_does_not_forward_param_groups_key():
    config = FSDPOptimizerConfig(lr=2.4e-6, override_optimizer_config={"param_groups": [ENCODER]})
    specs = optimizer_param_group_specs(config)
    assert specs == [ENCODER]
    groups = split_param_groups(Toy().named_parameters(), specs, config.lr)
    optimizer = build_optimizer([{"params": g["params"], "lr": g["lr"]} for g in groups], config)
    assert [g["lr"] for g in optimizer.param_groups] == [2.4e-6, 2.4e-7]
    assert isinstance(optimizer, torch.optim.AdamW)


def test_optimizer_param_group_specs_default_empty():
    assert optimizer_param_group_specs(FSDPOptimizerConfig(lr=1e-6)) == []


@pytest.mark.parametrize(
    "custom,step,expected",
    [
        (None, 400, False),
        ({}, 400, False),
        ({"lora_base_resync_freq": 0}, 400, False),
        ({"lora_base_resync_freq": 400}, 0, False),
        ({"lora_base_resync_freq": 400}, 399, False),
        ({"lora_base_resync_freq": 400}, 400, True),
        ({"lora_base_resync_freq": 100}, 200, True),
        ({"lora_base_resync_freq": 100}, None, False),
    ],
)
def test_lora_base_resync_due(custom, step, expected):
    assert lora_base_resync_due(custom, step) is expected


def test_unfreeze_param_groups_enables_encoder_grad_path():
    from types import SimpleNamespace

    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

    model = Toy().requires_grad_(False)
    model.embed_tokens_extend.freeze_audio_processor = True
    engine = SimpleNamespace(
        engine_config=SimpleNamespace(forward_only=False),
        optimizer_config=FSDPOptimizerConfig(lr=1e-6, override_optimizer_config={"param_groups": [ENCODER]}),
        rank=1,
    )
    FSDPEngine._unfreeze_param_groups(engine, model)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {
        "embed_tokens_extend.encoder.weight",
        "embed_tokens_extend.encoder.bias",
        "embed_tokens_extend.audio_projection.weight",
        "embed_tokens_extend.audio_projection.bias",
    }
    assert model.embed_tokens_extend.freeze_audio_processor is False


def test_unfreeze_param_groups_keeps_encoder_frozen_when_only_projector_trains():
    from types import SimpleNamespace

    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

    model = Toy().requires_grad_(False)
    model.embed_tokens_extend.freeze_audio_processor = True
    projector = {"pattern": r"audio_projection\.", "lr": 1e-7}
    engine = SimpleNamespace(
        engine_config=SimpleNamespace(forward_only=False),
        optimizer_config=FSDPOptimizerConfig(lr=1e-6, override_optimizer_config={"param_groups": [projector]}),
        rank=1,
    )
    FSDPEngine._unfreeze_param_groups(engine, model)
    assert model.embed_tokens_extend.freeze_audio_processor is True
