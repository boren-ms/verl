# SPDX-License-Identifier: Apache-2.0
"""Quantization helpers for Qwen3.5-Audio (no vLLM import at module level)."""

_MAPPED_PREFIX = "language_model.model."


def language_model_ignored_layers(ignored_layers):
    """Add the prefixes the language model actually registers its layers under.

    vLLM maps ``ignored_layers`` with ``hf_to_vllm_mapper`` (``model.layers.*`` ->
    ``language_model.model.layers.*``, the attribute path) and then compares them
    with layer *prefixes*. This model builds its language model with an empty
    prefix, so those prefixes are ``model.layers.*``; without the extra names no
    language-model layer would ever be skipped.
    """
    if not ignored_layers:
        return ignored_layers
    extra = [name[len("language_model.") :] for name in ignored_layers if name.startswith(_MAPPED_PREFIX)]
    return list(dict.fromkeys([*ignored_layers, *extra]))
