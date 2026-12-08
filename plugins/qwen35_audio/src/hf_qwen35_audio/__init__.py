# Copyright 2026 Individual Contributor: Bo Ren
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

# Self-contained Qwen3.5 Audio model for HF trust_remote_code deployment.
import importlib
import os

# Spawned vLLM workers unpickle this package's config before loading general
# plugins. Bind FlashInfer's import-time CUDA runtime before the model imports
# TileLang, whose libcudart_stub.so also matches FlashInfer's library lookup.
if os.environ.get("VLLM_CUDART_SO_PATH") and importlib.util.find_spec("flashinfer") is not None:
    import torch  # noqa: F401 -- load the real CUDA runtime before FlashInfer

    importlib.import_module("flashinfer.comm")

from .configuration_qwen3_5_audio import Qwen3_5AudioConfig
from .modeling_qwen3_5_audio import Qwen3_5AudioForCausalLM

__all__ = ["Qwen3_5AudioConfig", "Qwen3_5AudioForCausalLM", "register_hf_audio_model"]


def register_hf_audio_model() -> None:
    """Register Qwen3.5-Audio with the Transformers Auto* registries.

    Once registered, ``AutoConfig`` / ``AutoModelForCausalLM`` / ``AutoProcessor``
    resolve ``model_type == "qwen3_5_audio"`` checkpoints to the implementation in
    this installed package, so loads no longer depend on the per-checkpoint
    ``trust_remote_code`` ``*.py`` copies (which can be stale or missing). Load the
    checkpoint with ``trust_remote_code=False`` (or strip ``auto_map`` from
    ``config.json``) so the registered package class takes precedence over any
    bundled remote code.

    Idempotent and best-effort: each registration is guarded so importing this
    package never fails if a class is already registered or Transformers internals
    differ across versions.
    """
    try:
        from transformers import AutoConfig, AutoModelForCausalLM
    except Exception:
        return

    try:
        AutoConfig.register("qwen3_5_audio", Qwen3_5AudioConfig, exist_ok=True)
    except Exception:
        pass
    try:
        AutoModelForCausalLM.register(Qwen3_5AudioConfig, Qwen3_5AudioForCausalLM, exist_ok=True)
    except Exception:
        pass

    # The processor (and its audio feature extractor) are optional extras; register
    # them when available so ``AutoProcessor.from_pretrained`` also resolves locally.
    try:
        from transformers import AutoProcessor

        from .processing_qwen3_5_audio import Qwen3_5AudioProcessor

        AutoProcessor.register(Qwen3_5AudioConfig, Qwen3_5AudioProcessor, exist_ok=True)
    except Exception:
        pass


# Register on import so that simply importing this package (or the parent
# ``vllm_qwen35_audio`` plugin) wires the Auto* registries.
register_hf_audio_model()
