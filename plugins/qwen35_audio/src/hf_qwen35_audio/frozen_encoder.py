"""Frozen copy of a checkpoint's audio encoder, e.g. as the target of a feature-consistency loss.

``frozen_audio_encoder`` is the ``builder`` for verl's ``FSDPEngineConfig.feature_consistency``::

    feature_consistency:
      coef: 1.0
      module: embed_tokens_extend.encoder
      builder: hf_qwen35_audio.frozen_encoder:frozen_audio_encoder
      inputs: [clean_input_audio_embeds, clean_audio_attention_mask]

It rebuilds only ``model.embed_tokens_extend`` from the checkpoint config, loads
the encoder weights from the checkpoint's safetensors (strictly), and returns the
encoder. Called like the trained encoder: ``encoder(input_audio_embeds,
audio_attention_mask) -> (features, masks)``.
"""

from __future__ import annotations

import json
import os

import torch

PREFIX = "model.embed_tokens_extend.encoder."


def _encoder_state(local_path: str) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    index = os.path.join(local_path, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as stream:
            weight_map = json.load(stream)["weight_map"]
        files = sorted({file for name, file in weight_map.items() if name.startswith(PREFIX)})
    else:
        files = ["model.safetensors"]
    state = {}
    for file in files:
        with safe_open(os.path.join(local_path, file), framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name.startswith(PREFIX):
                    state[name[len(PREFIX) :]] = handle.get_tensor(name)
    if not state:
        raise ValueError(f"No {PREFIX}* weights in {local_path}")
    return state


def frozen_audio_encoder(local_path: str, device, dtype) -> torch.nn.Module:
    from transformers import AutoConfig

    from .audio_embedding import AudioEmbedding

    config = AutoConfig.from_pretrained(local_path)
    embd_layer = config.embd_layer
    kwargs = dict(embd_layer) if isinstance(embd_layer, dict) else {}
    kwargs.pop("embedding_cls", None)
    encoder = AudioEmbedding(config, **kwargs).encoder
    encoder.load_state_dict(_encoder_state(local_path), strict=True)
    encoder.eval().requires_grad_(False)
    return encoder.to(device=device, dtype=dtype)
