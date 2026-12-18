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

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from verl.workers.config import FSDPEngineConfig
from verl.workers.engine.fsdp import transformer_impl
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine, freeze_parameters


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


def _tiny_model_dir(tmp_path):
    from transformers import LlamaConfig

    LlamaConfig(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        architectures=["LlamaForCausalLM"],
    ).save_pretrained(tmp_path)
    return str(tmp_path)


def test_model_config_accepts_freeze_modules_from_hydra(tmp_path):
    # Hydra instantiates the frozen dataclass; __post_init__ must not reassign the field.
    from omegaconf import OmegaConf

    from verl.utils.config import omega_conf_to_dataclass

    conf = OmegaConf.create(
        {
            "_target_": "verl.workers.config.model.HFModelConfig",
            "path": _tiny_model_dir(tmp_path),
            "load_tokenizer": False,
            "freeze_modules": [r"model\.embed_tokens_extend\."],
        }
    )
    config = omega_conf_to_dataclass(conf)
    assert list(config.freeze_modules) == [r"model\.embed_tokens_extend\."]
    with pytest.raises(Exception, match="LoRA already freezes"):
        omega_conf_to_dataclass(OmegaConf.merge(conf, {"lora_rank": 8}))


class _FreezeDecoder(nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        self.q_proj = nn.Linear(16, 16, device=device)
        self.v_proj = nn.Linear(16, 16, device=device)

    def forward(self, inputs):
        return self.v_proj(self.q_proj(inputs))


class _WrapAudioLM(nn.Module):
    _no_split_modules = ["_FreezeDecoder"]

    def __init__(self, device="cpu"):
        super().__init__()
        self.embed_tokens = nn.Embedding(8, 16, device=device)
        self.layers = nn.ModuleList([_FreezeDecoder(device)])
        self.lm_head = nn.Linear(16, 8, device=device)

    def forward(self, inputs):
        return self.lm_head(self.layers[0](self.embed_tokens(inputs)))


def _build_test_engine(module, pattern, qat_enabled):
    from verl.utils.qat.core import apply_qat
    from verl.utils.qat.linear import QATLinear

    def apply_test_qat(model):
        model = apply_qat(model, {"enable": True, "mode": "w4a16"})
        for layer in model.modules():
            if isinstance(layer, QATLinear):
                # Exercise real parameter replacement without requiring CUDA fake-quant kernels.
                layer.fake_quant_enabled = False
        return model

    return SimpleNamespace(
        rank=1,
        _is_lora=False,
        _qat_enabled=qat_enabled,
        model_config=SimpleNamespace(freeze_modules=[pattern], lora_rank=0, enable_activation_offload=False),
        engine_config=FSDPEngineConfig(
            strategy="fsdp", mixed_precision=dict.fromkeys(["param_dtype", "reduce_dtype", "buffer_dtype"], "fp32")
        ),
        _build_module=lambda: module,
        _apply_qat=apply_test_qat,
        _build_optimizer=lambda model: torch.optim.AdamW(model.parameters(), lr=0.1),
        _build_lr_scheduler=lambda optimizer: None,
    )


@pytest.mark.parametrize("pattern", [r"embed_tokens\.", r"layers\.0\.q_proj\."])
@pytest.mark.parametrize("qat_enabled", [False, True])
def test_freeze_with_default_fsdp1_wrap_and_optimizer(tmp_path, monkeypatch, pattern, qat_enabled):
    import re

    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import FullyShardedDataParallel

    class CPUFSDP(FullyShardedDataParallel):
        def __init__(self, *args, **kwargs):
            # CPU/gloo has no GPU buffers to synchronize; retain real wrapping and flattening.
            kwargs["sync_module_states"] = False
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(transformer_impl, "FSDP", CPUFSDP)
    monkeypatch.setattr(transformer_impl, "get_device_id", lambda: torch.device("cpu"))
    monkeypatch.setattr(transformer_impl, "log_gpu_memory_usage", lambda *args, **kwargs: None)
    torch.distributed.init_process_group("gloo", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1)
    try:
        module = _WrapAudioLM()
        engine = _build_test_engine(module, pattern, qat_enabled)
        engine.device_mesh = init_device_mesh("cpu", (1,))
        original_params = {}

        def wrap(model):
            original_params.update(model.named_parameters())
            return FSDPEngine._build_fsdp_module(engine, model)

        engine._build_fsdp_module = wrap
        FSDPEngine._build_model_optimizer(engine)
        assert engine.engine_config.use_orig_params is False
        frozen = {name for name in original_params if re.match(pattern, name)}
        assert frozen
        assert {name for name, param in original_params.items() if not param.requires_grad} == frozen
        before = {name: param.detach().clone() for name, param in original_params.items()}
        engine.module(torch.tensor([1, 2])).sum().backward()
        engine.optimizer.step()
        for name in frozen:
            assert original_params[name].grad is None
            assert torch.equal(original_params[name], before[name])
        assert any(
            not torch.equal(param, before[name]) for name, param in original_params.items() if name not in frozen
        )
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_freeze_is_applied_to_qat_replacement_parameters(monkeypatch, device):
    from verl.utils.qat.linear import QATLinear

    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(transformer_impl, "log_gpu_memory_usage", lambda *args, **kwargs: None)
    engine = _build_test_engine(_WrapAudioLM(device), r"layers\.0\.q_proj\.", qat_enabled=True)
    engine._build_fsdp_module = lambda module: module
    FSDPEngine._build_model_optimizer(engine)
    assert isinstance(engine.module.layers[0].q_proj, QATLinear)
    assert not engine.module.layers[0].q_proj.weight.requires_grad
    assert not engine.module.layers[0].q_proj.bias.requires_grad
    assert engine.module.layers[0].v_proj.weight.requires_grad
