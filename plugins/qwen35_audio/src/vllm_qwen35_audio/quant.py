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
