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
"""max_lora_rank above vLLM's MaxLoRARanks (opt-in model.lora.vllm_allow_rank_above_limit)."""

import pickle
import types

import pytest

pytest.importorskip("vllm")

from vllm.config.lora import LoRAConfig  # noqa: E402
from vllm.lora.peft_helper import PEFTHelper  # noqa: E402

from verl.workers.rollout.vllm_rollout.utils import (  # noqa: E402
    get_vllm_max_lora_rank,
    vllm_cli_max_lora_rank,
    widen_vllm_lora_config_rank,
)


def test_rank_selection():
    assert get_vllm_max_lora_rank(320) == 320
    assert get_vllm_max_lora_rank(300) == 320
    assert get_vllm_max_lora_rank(320, allow_above_vllm_limit=True) == 320
    with pytest.raises(ValueError, match="vllm_allow_rank_above_limit"):
        get_vllm_max_lora_rank(640)
    assert get_vllm_max_lora_rank(640, allow_above_vllm_limit=True) == 640
    assert vllm_cli_max_lora_rank(640) == 512
    assert vllm_cli_max_lora_rank(320) == 320


def test_widen_after_validation_survives_pickle_and_admits_the_adapter():
    with pytest.raises(ValueError):  # pydantic ValidationError: the Literal is the only limit
        LoRAConfig(max_lora_rank=640)
    cfg = types.SimpleNamespace(lora_config=LoRAConfig(max_lora_rank=vllm_cli_max_lora_rank(640)))
    widen_vllm_lora_config_rank(cfg, 640)
    lora_config = pickle.loads(pickle.dumps(cfg.lora_config))
    assert lora_config.max_lora_rank == 640
    PEFTHelper.from_dict({"r": 640, "lora_alpha": 1280, "target_modules": ["q_proj"]}).validate_legal(lora_config)
    with pytest.raises(ValueError):
        PEFTHelper.from_dict({"r": 768, "lora_alpha": 1536, "target_modules": ["q_proj"]}).validate_legal(lora_config)


def test_widen_is_a_no_op_within_the_limit_or_without_lora():
    cfg = types.SimpleNamespace(lora_config=LoRAConfig(max_lora_rank=320))
    widen_vllm_lora_config_rank(cfg, 320)
    assert cfg.lora_config.max_lora_rank == 320
    widen_vllm_lora_config_rank(types.SimpleNamespace(lora_config=None), 640)
