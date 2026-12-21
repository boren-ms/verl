# Copyright 2026 Microsoft Corporation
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
"""Packed (remove-padding) qwen3_5_audio log-probs must equal per-sequence log-probs."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch

native = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5", exc_type=ImportError)


def _token_log_probs(logits, tokens):
    return torch.log_softmax(logits[:, :-1].float(), -1).gather(-1, tokens[:, 1:, None]).squeeze(-1)


@pytest.mark.parametrize("lengths", [[1, 1, 1], [5, 4], [63, 3], [65, 2, 17]])
def test_packed_log_probs_match_unpacked(monkeypatch, lengths):
    from transformers.integrations import flash_attention

    from verl.models.transformers.monkey_patch import apply_monkey_patch

    for owner, name in [
        (native.Qwen3_5DecoderLayer, "forward"),
        (native.Qwen3_5GatedDeltaNet, "forward"),
        (flash_attention, "_flash_attention_forward"),
    ]:
        monkeypatch.setattr(owner, name, getattr(owner, name))  # restored after the test
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "plugins/qwen35_audio/src"))
    audio = pytest.importorskip("hf_qwen35_audio", exc_type=ImportError)

    torch.manual_seed(7)
    config = audio.Qwen3_5AudioConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=2, head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=4,
        linear_value_head_dim=4, linear_conv_kernel_dim=4, layer_types=["linear_attention", "full_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 1e4, "partial_rotary_factor": 1.0,
                         "mrope_section": [1, 1, 2]},
        audio_processor={"name": "flash", "config": {
            "input_size": 8, "hidden_size": 16, "num_attention_heads": 2, "num_hidden_layers": 1,
            "intermediate_size": 32, "rope_theta": 1e4, "frontend_type": "temporal_conv", "frontend_window_size": 2}},
    )  # fmt: skip
    config._attn_implementation = "eager"
    no_kernels = dict(causal_conv1d_fn=None, chunk_gated_delta_rule=None, FusedRMSNormGated=None)
    with patch.multiple(native, **no_kernels):  # CPU torch path; GPU kernels are covered by the R8 replay
        model = audio.Qwen3_5AudioForCausalLM(config).eval()
    apply_monkey_patch(model, use_remove_padding=True, use_fused_kernels=False)

    tokens = torch.randint(1, 64, (1, sum(lengths)))
    positions = torch.cat([torch.arange(n) for n in lengths]).unsqueeze(0)
    cu_seqlens = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    with torch.no_grad():
        packed = model(tokens, position_ids=positions, use_cache=False, cu_seqlens=cu_seqlens,
                       cu_seqlens_cpu=cu_seqlens).logits  # fmt: skip
        for i, part in enumerate(torch.split(tokens, lengths, dim=1)):
            start, end = cu_seqlens[i], cu_seqlens[i + 1]
            expected = _token_log_probs(model(part, use_cache=False).logits, part)
            torch.testing.assert_close(_token_log_probs(packed[:, start:end], part), expected, atol=1e-5, rtol=1e-4)
