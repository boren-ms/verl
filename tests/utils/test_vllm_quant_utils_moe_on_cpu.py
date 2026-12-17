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

"""CPU tests for fused-MoE handling in ``verl/utils/vllm/vllm_quant_utils.py``.

vLLM 0.24.0 (MoE refactor, vllm-project/vllm#41184) turned ``FusedMoE`` from an
``nn.Module`` class into a factory *function* that returns a ``MoERunner``, and
moved the fused expert weights onto a ``RoutedExperts`` submodule
(``experts`` -> ``experts.routed_experts``). The old code called
``isinstance(module, FusedMoE)`` which raised
``TypeError: isinstance() arg 2 must be a type`` once ``FusedMoE`` became a
function. These tests exercise both the pre-0.24 and post-0.24 module layouts
with lightweight fakes (no real vLLM required).
"""

import ast
import importlib.util
import os
import sys
import types
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
_VLLM_UTILS_DIR = _REPO_ROOT / "verl/utils/vllm"
_MODULE_PATH = _VLLM_UTILS_DIR / "vllm_quant_utils.py"


def _make_module(name: str) -> types.ModuleType:
    return types.ModuleType(name)


def _load_quant_utils(fused_moe_is_function: bool):
    """Load ``vllm_quant_utils`` with vLLM/verl heavyweight deps stubbed.

    Args:
        fused_moe_is_function: when True, emulate vLLM >= 0.24 where ``FusedMoE``
            is a factory function and the expert weights live on ``RoutedExperts``
            owned by a ``MoERunner``. When False, emulate vLLM < 0.24 where
            ``FusedMoE`` is the ``nn.Module`` class holding the weights.

    Returns:
        (module, namespace) where ``namespace`` exposes the fake classes used to
        build test models so callers can assert against the exact class objects
        the loaded module resolved.
    """

    class _FakeLinearBase(torch.nn.Module):
        def __init__(self, dtype=torch.float8_e4m3fn):
            super().__init__()
            self.weight = torch.empty(2, 2, dtype=dtype)

    ns: dict = {"LinearBase": _FakeLinearBase}

    fused_moe_pkg = _make_module("vllm.model_executor.layers.fused_moe")
    fused_moe_layer = _make_module("vllm.model_executor.layers.fused_moe.layer")
    linear_mod = _make_module("vllm.model_executor.layers.linear")
    linear_mod.LinearBase = _FakeLinearBase

    if fused_moe_is_function:

        class _FakeRoutedExperts(torch.nn.Module):
            def __init__(self, dtype=torch.float8_e4m3fn):
                super().__init__()
                self.w13_weight = torch.empty(2, 2, dtype=dtype)
                self.w2_weight = torch.empty(2, 2, dtype=dtype)

        class _FakeMoERunner(torch.nn.Module):
            def __init__(self, dtype=torch.float8_e4m3fn):
                super().__init__()
                self.routed_experts = _FakeRoutedExperts(dtype)

        def _fused_moe_factory(*args, **kwargs):  # noqa: N802 - mirrors vLLM name
            return _FakeMoERunner()

        fused_moe_layer.FusedMoE = _fused_moe_factory
        fused_moe_pkg.FusedMoE = _fused_moe_factory
        fused_moe_pkg.RoutedExperts = _FakeRoutedExperts
        fused_moe_pkg.MoERunner = _FakeMoERunner
        ns.update(RoutedExperts=_FakeRoutedExperts, MoERunner=_FakeMoERunner)
    else:

        class _FakeFusedMoE(torch.nn.Module):
            def __init__(self, dtype=torch.float8_e4m3fn):
                super().__init__()
                self.w13_weight = torch.empty(2, 2, dtype=dtype)
                self.w2_weight = torch.empty(2, 2, dtype=dtype)

        fused_moe_layer.FusedMoE = _FakeFusedMoE
        fused_moe_pkg.FusedMoE = _FakeFusedMoE
        ns.update(FusedMoE=_FakeFusedMoE)

    # verl leaf modules that pull in torch/triton or vLLM at import time.
    fake_kernel = _make_module("verl.utils.kernel.fp8_kernel")
    fake_kernel.scaled_fp8_blockwise = lambda *a, **k: (None, None)

    # The vllm_fp8_utils / vllm_fp4_utils siblings only touch vLLM inside
    # function bodies, so they can be imported for real. Stub the package
    # ``__init__`` (which does pull heavyweight deps) but point its search path
    # at the real directory so the submodule imports still resolve.
    fake_vllm_pkg = _make_module("verl.utils.vllm")
    fake_vllm_pkg.__path__ = [str(_VLLM_UTILS_DIR)]

    fakes = {
        "vllm": _make_module("vllm"),
        "vllm.model_executor": _make_module("vllm.model_executor"),
        "vllm.model_executor.layers": _make_module("vllm.model_executor.layers"),
        "vllm.model_executor.layers.fused_moe": fused_moe_pkg,
        "vllm.model_executor.layers.fused_moe.layer": fused_moe_layer,
        "vllm.model_executor.layers.linear": linear_mod,
        "verl.utils.kernel": _make_module("verl.utils.kernel"),
        "verl.utils.kernel.fp8_kernel": fake_kernel,
        "verl.utils.vllm": fake_vllm_pkg,
    }

    saved = {name: sys.modules.get(name) for name in fakes}
    preexisting = set(sys.modules)
    try:
        sys.modules.update(fakes)
        spec = importlib.util.spec_from_file_location("verl_vllm_quant_utils_under_test", _MODULE_PATH)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
    finally:
        # The sibling modules imported above are bound to the stubbed package,
        # so drop them rather than leave them for the next importer.
        for name in set(sys.modules) - preexisting:
            if name.startswith("verl.utils.vllm."):
                sys.modules.pop(name, None)
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev
    return module, ns


PACKED_MODULES_MAPPING = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "gate_up_proj": ["gate_proj", "up_proj"],
}


def _build_model(ns: dict, moe_dtype=torch.float8_e4m3fn):
    """Build ``model.layers.0`` with an attention linear and a fused-MoE block."""
    linear_cls = ns["LinearBase"]
    moe_cls = ns.get("MoERunner") or ns.get("FusedMoE")

    attn = torch.nn.Module()
    attn.qkv_proj = linear_cls(torch.float8_e4m3fn)

    mlp = torch.nn.Module()
    mlp.experts = moe_cls(moe_dtype)
    mlp.gate = linear_cls(torch.bfloat16)  # router: must NOT be treated as fp8

    layer0 = torch.nn.Module()
    layer0.self_attn = attn
    layer0.mlp = mlp

    inner = torch.nn.Module()
    inner.layers = torch.nn.ModuleList([layer0])

    model = torch.nn.Module()
    model.model = inner
    model.packed_modules_mapping = PACKED_MODULES_MAPPING
    return model


def test_new_vllm_resolves_routed_experts_and_does_not_crash():
    """vLLM >= 0.24: per-expert names must resolve to RoutedExperts, no TypeError."""
    mod, ns = _load_quant_utils(fused_moe_is_function=True)
    model = _build_model(ns)

    routed_experts = model.model.layers[0].mlp.experts.routed_experts
    assert isinstance(routed_experts, ns["RoutedExperts"])

    # Class resolution landed on the concrete post-refactor classes.
    assert ns["RoutedExperts"] in mod._EXPERT_WEIGHT_CLASSES
    assert ns["MoERunner"] in mod._MOE_STOP_CLASSES

    # The exact name that crashed before the fix: a per-expert HF weight that
    # walks into the fused-MoE block (index + proj remapped to gate_up_proj).
    name = "model.layers.0.mlp.experts.0.gate_proj.weight"
    resolved = mod.get_module_from_param_name(model, name)
    assert resolved is routed_experts

    # Already-fused expert weight name resolves to the same holder.
    resolved_fused = mod.get_module_from_param_name(model, "model.layers.0.mlp.experts.w13_weight")
    assert resolved_fused is routed_experts


def test_new_vllm_is_fp8_weight_detects_moe_and_linear():
    mod, ns = _load_quant_utils(fused_moe_is_function=True)
    model = _build_model(ns, moe_dtype=torch.float8_e4m3fn)

    mod.fp8_state.seen_params.clear()
    mod.fp8_state.fp8_param_names.clear()

    # fp8 expert weight (per-expert HF name) -> detected as fp8
    assert mod.is_fp8_weight("model.layers.0.mlp.experts.0.gate_proj.weight", model) is True
    # fp8 attention linear -> detected as fp8
    assert mod.is_fp8_weight("model.layers.0.self_attn.q_proj.weight", model) is True
    # bf16 router gate -> NOT fp8
    assert mod.is_fp8_weight("model.layers.0.mlp.gate.weight", model) is False


def test_new_vllm_bf16_experts_not_flagged_fp8():
    mod, ns = _load_quant_utils(fused_moe_is_function=True)
    model = _build_model(ns, moe_dtype=torch.bfloat16)

    mod.fp8_state.seen_params.clear()
    mod.fp8_state.fp8_param_names.clear()

    assert mod.is_fp8_weight("model.layers.0.mlp.experts.0.gate_proj.weight", model) is False


def test_old_vllm_fusedmoe_class_still_supported():
    """vLLM < 0.24: FusedMoE is an nn.Module class holding the weights."""
    mod, ns = _load_quant_utils(fused_moe_is_function=False)
    model = _build_model(ns, moe_dtype=torch.float8_e4m3fn)

    assert ns["FusedMoE"] in mod._EXPERT_WEIGHT_CLASSES

    experts = model.model.layers[0].mlp.experts
    resolved = mod.get_module_from_param_name(model, "model.layers.0.mlp.experts.0.gate_proj.weight")
    assert resolved is experts

    mod.fp8_state.seen_params.clear()
    mod.fp8_state.fp8_param_names.clear()
    assert mod.is_fp8_weight("model.layers.0.mlp.experts.0.gate_proj.weight", model) is True


class _PrefixMapper:
    """Stand-in for vLLM's ``WeightsMapper`` (only ``_map_name`` is used)."""

    def __init__(self, prefixes):
        self.prefixes = prefixes

    def _map_name(self, key):
        for old, new in self.prefixes.items():
            if key.startswith(old):
                return new + key[len(old) :]
        return key


def test_hf_to_vllm_mapper_is_applied_before_module_lookup():
    """Multimodal wrappers rename HF keys; fp8 detection must follow the same mapping."""
    mod, ns = _load_quant_utils(fused_moe_is_function=True)
    language_model = _build_model(ns)
    wrapper = torch.nn.Module()
    wrapper.language_model = language_model
    wrapper.packed_modules_mapping = PACKED_MODULES_MAPPING
    wrapper.hf_to_vllm_mapper = _PrefixMapper({"model.layers.": "language_model.model.layers."})

    name = "model.layers.0.self_attn.q_proj.weight"
    qkv_proj = language_model.model.layers[0].self_attn.qkv_proj
    assert mod.get_module_from_param_name(wrapper, name) is qkv_proj
    assert mod.is_fp8_weight(name, wrapper)
    assert not mod.is_fp8_weight("model.layers.0.mlp.gate.weight", wrapper)


def test_fp8_block_ignored_layers_keep_routers_and_gdn_ba_in_bf16():
    mod, _ = _load_quant_utils(fused_moe_is_function=True)
    text = types.SimpleNamespace(num_hidden_layers=4, layer_types=["linear_attention", "full_attention"] * 2)
    ignored = mod.fp8_block_ignored_layers(types.SimpleNamespace(text_config=text))

    assert [f"model.layers.{i}.mlp.gate" for i in range(4)] == ignored[:4]
    for layer in (0, 2):
        for prefix in ("model.layers", "model.language_model.layers"):
            assert f"{prefix}.{layer}.linear_attn.in_proj_b" in ignored
            assert f"{prefix}.{layer}.linear_attn.in_proj_a" in ignored
    assert not any(".1.linear_attn" in name or ".3.linear_attn" in name for name in ignored)
    assert not any("in_proj_qkv" in name for name in ignored)

    # Configs without linear attention keep the previous behaviour (routers only).
    plain = mod.fp8_block_ignored_layers(types.SimpleNamespace(num_hidden_layers=2))
    assert plain == ["model.layers.0.mlp.gate", "model.layers.1.mlp.gate"]


def test_server_apply_quantization_passes_gdn_ignored_layers_to_vllm(monkeypatch):
    mod, _ = _load_quant_utils(fused_moe_is_function=True)
    monkeypatch.setitem(sys.modules, "verl.utils.vllm.vllm_quant_utils", mod)
    # Execute the whole production config entry point with only the GPU patch
    # stubbed. Restoring the old router-only expression must break this test.
    path = _REPO_ROOT / "verl/workers/rollout/vllm_rollout/vllm_async_server.py"
    tree = ast.parse(path.read_text())
    server = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "vLLMHttpServer")
    method = next(
        node for node in server.body if isinstance(node, ast.FunctionDef) and node.name == "_apply_quantization"
    )
    unit = ast.fix_missing_locations(
        ast.Module(
            body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), method],
            type_ignores=[],
        )
    )
    patches = []
    namespace = {"os": os, "apply_vllm_quant_patches": lambda: patches.append(True)}
    exec(compile(unit, str(path), "exec"), namespace)
    text = types.SimpleNamespace(num_hidden_layers=2, layer_types=["linear_attention", "full_attention"])
    instance = types.SimpleNamespace(
        config=types.SimpleNamespace(quantization="fp8", quantization_config_file=None),
        model_config=types.SimpleNamespace(hf_config=types.SimpleNamespace(text_config=text, num_hidden_layers=2)),
    )
    # Restore the environment even if the production method raises.
    monkeypatch.setenv("VERL_VLLM_FP8_QUANT_ENABLED", "0")
    quantization, overrides = namespace["_apply_quantization"](instance)
    assert quantization == "fp8"
    assert patches == [True]
    assert os.environ["VERL_VLLM_FP8_QUANT_ENABLED"] == "1"
    config = overrides["quantization_config"]
    assert config["quant_method"] == "fp8"
    assert config["weight_block_size"] == [128, 128]
    assert set(config["ignored_layers"]) == {
        "model.layers.0.mlp.gate",
        "model.layers.1.mlp.gate",
        "model.layers.0.linear_attn.in_proj_a",
        "model.layers.0.linear_attn.in_proj_b",
        "model.language_model.layers.0.linear_attn.in_proj_a",
        "model.language_model.layers.0.linear_attn.in_proj_b",
    }
