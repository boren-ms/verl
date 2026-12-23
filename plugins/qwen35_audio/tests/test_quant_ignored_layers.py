# Copyright 2026 Bo Ren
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
import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from vllm_qwen35_audio.quant import language_model_ignored_layers


def test_mapped_names_also_match_unprefixed_language_model_layers():
    ignored = [
        "language_model.model.layers.0.linear_attn.in_proj_b",
        "model.language_model.layers.0.linear_attn.in_proj_b",
        "embed_tokens_extend.encoder.proj",
    ]
    out = language_model_ignored_layers(ignored)
    assert out[: len(ignored)] == ignored
    assert "model.layers.0.linear_attn.in_proj_b" in out
    assert len(out) == len(ignored) + 1


def test_empty_or_none_unchanged():
    assert language_model_ignored_layers(None) is None
    assert language_model_ignored_layers([]) == []


@pytest.mark.parametrize("quant_method", ["fp8", "online", "torchao", None])
def test_model_init_only_expands_fp8_ignored_layers_before_building_language_model(quant_method):
    # Execute the complete production initializer without importing GPU/audio deps.
    # Keeping its statements intact makes removal of the helper call fail here.
    path = Path(__file__).parents[1] / "src/vllm_qwen35_audio/qwen3_5_audio.py"
    tree = ast.parse(path.read_text())
    model = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Qwen3_5AudioForCausalLM"
    )
    init = next(node for node in model.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    model.bases = [ast.parse("torch.nn.Module", mode="eval").body]
    model.keywords = []
    model.decorator_list = []
    model.body = [init]
    unit = ast.fix_missing_locations(
        ast.Module(
            body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), model],
            type_ignores=[],
        )
    )
    ignored = ["language_model.model.layers.0.mlp.experts"]
    original = ignored.copy()
    quant_config = SimpleNamespace(get_name=lambda: quant_method, ignored_layers=ignored) if quant_method else None
    if quant_method == "online":
        # OnlineQuantizationConfig.get_name() is "online" even for INT8 MoE.
        quant_config.args = SimpleNamespace(linear=None, moe="int8_per_channel", ignore=ignored)
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(embd_layer="stub"), multimodal_config=object()),
        quant_config=quant_config,
    )
    seen = []

    def build_language_model(*, vllm_config, prefix):
        assert vllm_config is config
        assert prefix == ""
        seen.append(None if quant_config is None else list(quant_config.ignored_layers))
        return SimpleNamespace(make_empty_intermediate_tensors=object())

    namespace = {
        "torch": torch,
        "nullcontext": nullcontext,
        "get_pp_group": lambda: SimpleNamespace(world_size=1),
        "AudioEmbedding": lambda *args, **kwargs: object(),
        "Qwen3_5ForCausalLM": build_language_model,
        "maybe_prefix": lambda prefix, name: name if not prefix else f"{prefix}.{name}",
        "language_model_ignored_layers": language_model_ignored_layers,
    }
    exec(compile(unit, str(path), "exec"), namespace)
    instance = namespace["Qwen3_5AudioForCausalLM"](vllm_config=config)
    assert instance.quant_config is quant_config
    expected = original + ["model.layers.0.mlp.experts"] if quant_method == "fp8" else original
    assert seen == [expected if quant_config else None]
    assert ignored == original
    if quant_config is not None and quant_method != "fp8":
        assert quant_config.ignored_layers is ignored
