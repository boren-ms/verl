# SPDX-License-Identifier: Apache-2.0
"""vLLM plugin registration for Qwen3.5-Audio."""

import importlib
import inspect
import os
import sys
import types
from contextlib import nullcontext
from typing import Any

ARCHITECTURE = "Qwen3_5AudioForCausalLM"
OFFICIAL_MODEL_CLASS = "vllm.model_executor.models.qwen3_5_audio:Qwen3_5AudioForCausalLM"


def _maybe_register_qwen35_config() -> None:
    """Best-effort config registration for official vLLM installs.

    Some vLLM versions already know the qwen3_5 config class. When they do, we
    register it with Transformers AutoConfig early so tokenizer/config loading
    can resolve converted Qwen3.5-Audio checkpoints without remote code.
    """
    native_hf_qwen35_text = _native_hf_qwen35_text_available()

    try:
        from transformers import AutoConfig
        from vllm.transformers_utils.config import _CONFIG_REGISTRY
        from vllm.transformers_utils.configs.qwen3_5 import (
            Qwen3_5Config,
            Qwen3_5TextConfig,
        )
    except Exception:
        return

    _CONFIG_REGISTRY.setdefault("qwen3_5", Qwen3_5Config)
    _CONFIG_REGISTRY.setdefault("qwen3_5_text", Qwen3_5TextConfig)
    if not native_hf_qwen35_text:
        AutoConfig.register("qwen3_5", Qwen3_5Config, exist_ok=True)
        AutoConfig.register("qwen3_5_text", Qwen3_5TextConfig, exist_ok=True)


def _native_hf_qwen35_text_available() -> bool:
    try:
        from transformers import AutoConfig, AutoModelForCausalLM

        config = AutoConfig.for_model("qwen3_5_text")
    except Exception:
        return False
    return type(config) in AutoModelForCausalLM._model_mapping.keys()


def register() -> None:
    """Register Qwen3.5-Audio with vLLM's out-of-tree model registry."""
    from vllm import ModelRegistry

    from .cuda_runtime import configure_cuda_runtime

    configure_cuda_runtime()
    _maybe_disable_cudnn()
    _maybe_register_qwen35_config()
    _maybe_register_hf_audio_model()
    _patch_lora_supported_modules()
    _patch_packed_lora_missing_groups()
    ModelRegistry.register_model(ARCHITECTURE, _resolve_model_class())


def _maybe_register_hf_audio_model() -> None:
    """Register the self-contained HF Qwen3.5-Audio classes with Transformers.

    Lets ``AutoConfig`` / ``AutoModelForCausalLM`` / ``AutoProcessor`` resolve
    ``qwen3_5_audio`` checkpoints to the installed ``hf_model`` package instead of
    per-checkpoint ``trust_remote_code`` ``*.py`` copies. Best-effort: the package
    is optional, so a missing import must not break vLLM plugin registration.
    """
    try:
        from hf_qwen35_audio import register_hf_audio_model
    except Exception:
        return
    try:
        register_hf_audio_model()
    except Exception:
        pass


# GatedDeltaNet (linear-attention) modules kept out of LoRA wrapping for every
# model this plugin is loaded with (the plugin patches vLLM globally).
_LORA_EXCLUDED_MODULE_SUFFIXES = (
    "in_proj_qkvz",
    "in_proj_ba",
    "conv1d",
)

# Exception, Qwen3.5-Audio only: its ``in_proj_qkvz`` is a 4-slice
# MergedColumnParallelLinear (output_sizes [k, k, v, v]) packed from the HF
# ``linear_attn.in_proj_qkv`` (Q+K+V) and ``in_proj_z``
# (``packed_modules_mapping["in_proj_qkvz"] = ["in_proj_qkv", "in_proj_z"]``).
# The student trains LoRA on ``in_proj_qkv``; excluding the layer dropped those
# deltas silently on the merge=false adapter path. vLLM 0.24 maps the 2 packed
# groups onto the 4 slices itself (``MergedColumnParallelLinearWithLoRA.
# expand_packed_lora`` splits the QKV lora_b by output_sizes and replicates
# lora_a; ``create_dummy_lora`` builds one dummy per slice for CUDA-graph
# warmup). The one gap, an adapter without ``in_proj_z`` LoRA, is handled by
# ``_patch_packed_lora_missing_groups`` for the layers marked here only.
#
# Other layouts keep the exclusion. E.g. Qwen3-Next also names a layer
# ``in_proj_qkvz`` but packs it as one interleaved slice (mapping
# ``["in_proj_qkvz"]``), whose TP>1 LoRA split vLLM 0.24 gets wrong.
# ``in_proj_ba`` / ``conv1d`` stay excluded everywhere: not training targets,
# and conv1d holds a reshaped conv kernel. An adapter that targets an excluded
# module now fails loudly in verl's tensor-LoRA loader instead of being ignored.
_QKVZ = "in_proj_qkvz"
_QKVZ_PACKED = ["in_proj_qkv", "in_proj_z"]
_QKVZ_SLICES = 4
_SPLIT_QKVZ_ATTR = "_qwen35_audio_split_qkvz_lora"


def _is_qwen35_audio_model(model: Any) -> bool:
    return any(cls.__name__ == ARCHITECTURE for cls in type(model).__mro__)


def enable_split_qkvz_lora(model: Any) -> bool:
    """Mark Qwen3.5-Audio's 4-slice ``in_proj_qkvz`` layers for LoRA; True if LoRA may wrap them.

    Only for a Qwen3.5-Audio model whose mapping is ``in_proj_qkvz -> [in_proj_qkv, in_proj_z]``
    and whose every ``in_proj_qkvz`` layer has 4 output slices; anything else stays excluded.
    """
    if not _is_qwen35_audio_model(model):
        return False
    if list(getattr(model, "packed_modules_mapping", {}).get(_QKVZ, [])) != _QKVZ_PACKED:
        return False
    layers = [m for name, m in model.named_modules() if name.rpartition(".")[2] == _QKVZ]
    if not layers or any(len(getattr(m, "output_sizes", ())) != _QKVZ_SLICES for m in layers):
        return False
    for m in layers:
        setattr(m, _SPLIT_QKVZ_ATTR, True)
    return True


def expand_packed_lora_groups(
    output_sizes: list[int],
    lora_a: list[Any],
    lora_b: list[Any],
) -> tuple[list[Any], list[Any]]:
    """Expand packed LoRA groups onto ``output_sizes`` slices, allowing one absent group.

    Same contract as vLLM's ``MergedColumnParallelLinearWithLoRA.expand_packed_lora``
    (a present group's lora_b rows equal the sum of the consecutive slices it covers;
    its lora_a is replicated per slice), except that one group may be ``None`` (no
    LoRA on that sub-module, e.g. ``in_proj_z``): it covers whatever slices the
    present groups leave, and those slices get ``None`` (zero delta after
    ``reset_lora``). Raises if the layout is not uniquely determined.
    """
    n = len(output_sizes)
    missing = [i for i, b in enumerate(lora_b) if b is None]
    if len(missing) == len(lora_b):
        return [None] * n, [None] * n
    if len(missing) > 1:
        raise ValueError(
            f"Cannot place {len(missing)} absent LoRA groups onto slices {output_sizes}; at most one is supported."
        )

    def expand(missing_cover: int):
        out_a: list[Any] = []
        out_b: list[Any] = []
        start = 0
        for a_i, b_i in zip(lora_a, lora_b, strict=True):
            if b_i is None:
                if start + missing_cover > n:
                    return None
                out_a += [None] * missing_cover
                out_b += [None] * missing_cover
                start += missing_cover
                continue
            rows, cu, covered = b_i.shape[0], 0, 0
            for j in range(start, n):
                cu += output_sizes[j]
                if cu == rows:
                    covered = j - start + 1
                    break
                if cu > rows:
                    return None
            if covered == 0:
                return None
            row = 0
            for j in range(start, start + covered):
                out_b.append(b_i[row : row + output_sizes[j], :])
                out_a.append(a_i)
                row += output_sizes[j]
            start += covered
        return (out_a, out_b) if start == n else None

    covers = range(1, n + 1) if missing else (0,)
    layouts = [r for c in covers if (r := expand(c)) is not None]
    if len(layouts) != 1:
        raise ValueError(
            f"Cannot uniquely split packed LoRA groups (rows "
            f"{[None if b is None else b.shape[0] for b in lora_b]}) into slices {output_sizes}."
        )
    return layouts[0]


def _patch_packed_lora_missing_groups() -> None:
    """Let vLLM's packed-LoRA expansion accept a sub-module without LoRA.

    vLLM 0.24 ``expand_packed_lora`` reads ``b_i.shape`` for every group, so an
    adapter with ``in_proj_qkv`` LoRA but no ``in_proj_z`` LoRA (``[B_qkv, None]``
    for the 4-slice ``in_proj_qkvz``) would crash in ``set_lora``. The class
    method is replaced globally, but only layers marked by
    ``enable_split_qkvz_lora`` with an absent group take the new branch; every
    other call keeps the original vLLM path.
    """
    try:
        from vllm.lora.layers.column_parallel_linear import MergedColumnParallelLinearWithLoRA
    except Exception:
        return

    original = getattr(MergedColumnParallelLinearWithLoRA, "expand_packed_lora", None)
    if original is None or getattr(original, "_qwen35_audio_patched", False):
        return

    def expand_packed_lora(self, lora_a, lora_b):  # type: ignore[no-untyped-def]
        if getattr(self.base_layer, _SPLIT_QKVZ_ATTR, False) and any(b is None for b in lora_b):
            return expand_packed_lora_groups(list(self.output_sizes), list(lora_a), list(lora_b))
        return original(self, lora_a, lora_b)

    expand_packed_lora._qwen35_audio_patched = True  # type: ignore[attr-defined]
    MergedColumnParallelLinearWithLoRA.expand_packed_lora = expand_packed_lora


def filter_supported_lora_modules(modules: list[str], model: Any = None) -> list[str]:
    """Drop `_LORA_EXCLUDED_MODULE_SUFFIXES` from vLLM's supported LoRA module suffixes.

    ``in_proj_qkvz`` is kept only when ``enable_split_qkvz_lora(model)`` accepts the model.
    """
    keep_qkvz = model is not None and enable_split_qkvz_lora(model)
    return [m for m in modules if m not in _LORA_EXCLUDED_MODULE_SUFFIXES or (keep_qkvz and m == _QKVZ)]


def _patch_lora_supported_modules() -> None:
    """Filter vLLM's auto-discovered LoRA-supported modules.

    Wraps `vllm.lora.utils.get_supported_lora_modules` to drop the module
    suffixes in `_LORA_EXCLUDED_MODULE_SUFFIXES`, except Qwen3.5-Audio's 4-slice
    `in_proj_qkvz` (see the comments there). This must run before `LLM(...)` is
    constructed so the LoRA model manager never wraps these layers.
    """
    try:
        from vllm.lora import model_manager as _lora_model_manager
        from vllm.lora import utils as _lora_utils
    except Exception:
        return

    if getattr(_lora_utils.get_supported_lora_modules, "_qwen35_audio_patched", False):
        return

    original = _lora_utils.get_supported_lora_modules

    def get_supported_lora_modules(model):  # type: ignore[no-untyped-def]
        return filter_supported_lora_modules(original(model), model)

    get_supported_lora_modules._qwen35_audio_patched = True  # type: ignore[attr-defined]
    _lora_utils.get_supported_lora_modules = get_supported_lora_modules
    # `vllm.lora.model_manager` imports the symbol at module load time, so we
    # have to rebind the already-imported reference as well.
    _lora_model_manager.get_supported_lora_modules = get_supported_lora_modules


def _maybe_disable_cudnn() -> None:
    if os.getenv("QWEN35_AUDIO_DISABLE_CUDNN") != "1":
        return

    import torch

    torch.backends.cudnn.enabled = False


def _resolve_model_class() -> str | type[Any]:
    """Resolve Qwen3.5-Audio model class from official vLLM or bundled shim."""
    try:
        _install_multimodal_profiling_compat()
        _install_multimodal_inputs_compat()
        _install_multimodal_processing_compat()
        _install_qwen35_text_model_compat()
        try:
            module = importlib.import_module("vllm.model_executor.models.qwen3_5_audio")
        except ModuleNotFoundError as e:
            if e.name != "vllm.model_executor.models.qwen3_5_audio":
                raise
            module = importlib.import_module("vllm_qwen35_audio.qwen3_5_audio")
        _install_qwen35_audio_model_compat(module)
        model_cls = getattr(module, ARCHITECTURE)
    except Exception as e:
        raise ImportError(
            f"Failed to load official vLLM Qwen3.5-Audio model: {e}\n"
            f"Please ensure you are using a vLLM version that includes "
            f"Qwen3.5-Audio support (0.11.0+)."
        ) from e

    # Patch in marker methods if missing (for older vLLM versions)
    if not hasattr(model_cls, "_mark_tower_model"):
        model_cls._mark_tower_model = _noop_model_marker
    if not hasattr(model_cls, "_mark_language_model"):
        model_cls._mark_language_model = _noop_model_marker

    return model_cls


def _install_multimodal_profiling_compat() -> None:
    try:
        importlib.import_module("vllm.multimodal.profiling")
        return
    except ModuleNotFoundError as e:
        if e.name != "vllm.multimodal.profiling":
            raise

    from vllm.multimodal.processing import BaseDummyInputsBuilder

    module = types.ModuleType("vllm.multimodal.profiling")
    module.BaseDummyInputsBuilder = BaseDummyInputsBuilder
    sys.modules["vllm.multimodal.profiling"] = module


def _install_multimodal_inputs_compat() -> None:
    import vllm.inputs as inputs
    import vllm.multimodal.inputs as multimodal_inputs

    try:
        from vllm.inputs import MultiModalDataDict
    except ImportError:
        MultiModalDataDict = dict

    if not hasattr(inputs, "MultiModalDataDict"):
        inputs.MultiModalDataDict = MultiModalDataDict
    if not hasattr(multimodal_inputs, "MultiModalDataDict"):
        multimodal_inputs.MultiModalDataDict = MultiModalDataDict


def _install_multimodal_processing_compat() -> None:
    import vllm.multimodal.processing as processing

    try:
        from vllm.multimodal.processing import processor
    except ImportError:
        processor = processing

    for name in (
        "BaseMultiModalProcessor",
        "BaseProcessingInfo",
        "PromptReplacement",
        "PromptUpdate",
        "ResolvedPromptUpdate",
    ):
        if not hasattr(processing, name) and hasattr(processor, name):
            setattr(processing, name, getattr(processor, name))


def _install_qwen35_text_model_compat() -> None:
    module = importlib.import_module("vllm.model_executor.models.qwen3_5")
    target_cls = module.Qwen3_5ForCausalLM
    source_cls = module.Qwen3_5ForConditionalGeneration

    for name in (
        "get_mamba_state_dtype_from_config",
        "get_mamba_state_shape_from_config",
        "get_mamba_state_copy_func",
    ):
        if hasattr(target_cls, name):
            continue
        method = getattr(source_cls, name)
        method_func = getattr(method, "__func__", method)
        setattr(target_cls, name, classmethod(method_func))


def _install_qwen35_audio_model_compat(module: Any) -> None:
    dummy_builder_cls = module.Qwen3_5AudioDummyInputsBuilder
    original = dummy_builder_cls.get_dummy_mm_data
    if getattr(original, "_qwen35_audio_compat", False):
        return
    supports_mm_options = "mm_options" in inspect.signature(original).parameters

    def get_dummy_mm_data(self, seq_len, mm_counts, mm_options=None):
        if supports_mm_options:
            return original(self, seq_len, mm_counts, mm_options or {})
        return original(self, seq_len, mm_counts)

    get_dummy_mm_data._qwen35_audio_compat = True
    dummy_builder_cls.get_dummy_mm_data = get_dummy_mm_data


def _noop_model_marker(*_args: object, **_kwargs: object):
    return nullcontext()
