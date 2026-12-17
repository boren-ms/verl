# SPDX-License-Identifier: Apache-2.0
"""MTP drafter for Qwen3.5-Audio checkpoints (speculative decoding only)."""

from collections.abc import Iterable

import torch
from vllm.model_executor.models.qwen3_5_mtp import Qwen3_5MTP


class Qwen3_5AudioMTP(Qwen3_5MTP):
    """Upstream Qwen3.5 MTP head; skips the audio encoder weights.

    The checkpoint stores the audio encoder under ``model.embed_tokens_extend``,
    which upstream's ``embed_tokens`` substring match would otherwise try to load.
    Audio positions receive the target's multimodal embeddings at draft time.
    """

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights((name, tensor) for name, tensor in weights if "embed_tokens_extend" not in name)
