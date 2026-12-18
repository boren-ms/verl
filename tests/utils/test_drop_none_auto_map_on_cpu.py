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
"""HF export after custom_object_save: a None auto_map key must not break config serialization."""

import pytest
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.dynamic_module_utils import custom_object_save

from verl.utils.checkpoint.fsdp_checkpoint_manager import drop_none_auto_map


class _RegisteredLM(LlamaForCausalLM):
    """Stands in for a model registered with AutoModel.register (its _auto_class stays None)."""


def _tiny_config():
    return LlamaConfig(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2)


def test_custom_object_save_adds_none_key_that_breaks_save(tmp_path):
    config = _tiny_config()
    config.auto_map = {"AutoConfig": "configuration_x.XConfig"}
    model = _RegisteredLM(config)
    custom_object_save(model, tmp_path, config=config)
    assert None in config.auto_map
    with pytest.raises(TypeError):
        config.save_pretrained(tmp_path / "broken")

    drop_none_auto_map(config)
    assert None not in config.auto_map and config.auto_map["AutoConfig"] == "configuration_x.XConfig"
    config.save_pretrained(tmp_path / "fixed")
    assert (tmp_path / "fixed" / "config.json").is_file()


def test_drop_none_auto_map_without_auto_map_is_noop():
    config = _tiny_config()
    drop_none_auto_map(config)
    assert getattr(config, "auto_map", None) is None


def test_hf_export_model_does_not_mutate_training_config(tmp_path):
    from transformers import AutoModelForCausalLM

    from verl.utils.checkpoint.fsdp_checkpoint_manager import build_hf_export_model

    config = _tiny_config()
    config.architectures = ["LlamaForCausalLM"]
    before = config.to_dict()
    for step in (1, 2):  # two checkpoints, as in training
        model = build_hf_export_model(AutoModelForCausalLM, config)
        assert model.config is not config
        model.to_empty(device="cpu")
        model.save_pretrained(tmp_path / f"step{step}")
    assert config.to_dict() == before
    assert not isinstance(getattr(config, "dtype", None), str)
