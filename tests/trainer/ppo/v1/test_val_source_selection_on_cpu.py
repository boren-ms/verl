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

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

trainer_base = pytest.importorskip("verl.trainer.ppo.v1.trainer_base")


def _batch():
    return {
        "input_ids": torch.arange(12).reshape(4, 3),
        "data_source": np.array(["u2", "e21", "u2", "coraal"], dtype=object),
        "raw_prompt": np.array(["a", "b", "c", "d"], dtype=object),
        "audio": [1, 2, 3, 4],
        "meta": "kept",
    }


def test_select_val_sources_keeps_matching_rows_in_order():
    selected = trainer_base._select_val_sources(_batch(), {"u2"})
    assert selected["input_ids"].tolist() == [[0, 1, 2], [6, 7, 8]]
    assert selected["data_source"].tolist() == ["u2", "u2"]
    assert selected["raw_prompt"].tolist() == ["a", "c"]
    assert selected["audio"] == [1, 3]
    assert selected["meta"] == "kept"


def test_select_val_sources_all_or_none():
    batch = _batch()
    assert trainer_base._select_val_sources(batch, {"u2", "e21", "coraal"}) is batch
    assert trainer_base._select_val_sources(batch, {"other"}) is None


def _light(step, **trainer):
    config = OmegaConf.create({"trainer": trainer})
    fake = SimpleNamespace(config=config, global_steps=step)
    return trainer_base.PPOTrainer._light_val_sources(fake)


def test_light_val_sources_schedule():
    assert _light(100) is None
    assert _light(100, val_light_sources=None, val_full_steps=[500]) is None
    assert _light(0, val_light_sources=["u2"], val_full_steps=[500]) == {"u2"}
    assert _light(100, val_light_sources=["u2"], val_full_steps=[500]) == {"u2"}
    assert _light(500, val_light_sources=["u2"], val_full_steps=[500]) is None
    assert _light(978, val_light_sources=["u2"], val_full_steps=None) == {"u2"}
