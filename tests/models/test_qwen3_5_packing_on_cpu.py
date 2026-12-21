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
"""Sample isolation of Qwen3.5 GatedDeltaNet state in packed (remove-padding) batches.

Ported from boren/rl_2611_dev 649892aaa to the cu_seqlens-based implementation in
``verl/models/transformers/qwen3_5.py``: packed boundaries are passed explicitly as
``cu_seqlens`` / ``cu_seqlens_cpu`` (as the FSDP engine does), instead of being inferred
from ``position_ids``.
"""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

native = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5", exc_type=ImportError)

from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig  # noqa: E402

from verl.models.transformers.qwen3_5 import (  # noqa: E402
    patch_qwen3_5_packed_linear_attention,
    qwen3_5_decoder_layer_forward,
)

AUDIO_SRC = Path(__file__).resolve().parents[2] / "plugins/qwen35_audio/src"


@pytest.fixture(autouse=True, scope="module")
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def restore_native_forwards(monkeypatch):
    # Every test may install class-level patches; register the originals for restoration.
    monkeypatch.setattr(native.Qwen3_5DecoderLayer, "forward", native.Qwen3_5DecoderLayer.forward)
    monkeypatch.setattr(native.Qwen3_5GatedDeltaNet, "forward", native.Qwen3_5GatedDeltaNet.forward)


def _install(monkeypatch):
    """Same class-level patch that ``apply_monkey_patch`` installs for qwen3_5_audio."""
    # restore_native_forwards has registered the originals, so this patch is undone after the test.
    patch_qwen3_5_packed_linear_attention()


def _torch_kernels_only():
    # Optional CUDA kernels must not turn these CPU regressions into CUDA-only tests.
    return patch.multiple(
        native,
        causal_conv1d_fn=None,
        causal_conv1d_update=None,
        chunk_gated_delta_rule=None,
        fused_recurrent_gated_delta_rule=None,
        FusedRMSNormGated=None,
        is_fast_path_available=False,
    )


def _text_config(**overrides):
    config = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "full_attention"],
        attention_dropout=0.0,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
            "mrope_section": [1, 1, 2],
        },
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    config._attn_implementation = "eager"
    return config


def _model(*, use_fast_kernels=False, **config_overrides):
    torch.manual_seed(7)
    config = _text_config(**config_overrides)
    with nullcontext() if use_fast_kernels else _torch_kernels_only():
        return native.Qwen3_5ForCausalLM(config).eval()


def _tokens(lengths):
    total = sum(lengths)
    tokens = (torch.arange(total) % 61 + 1).unsqueeze(0)
    positions = torch.cat([torch.arange(length) for length in lengths]).unsqueeze(0)
    return tokens, positions


def _packed_kwargs(lengths, device="cpu"):
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    return {"cu_seqlens": cu.to(device), "cu_seqlens_cpu": cu}


def _packed(model, tokens, positions, lengths, **kwargs):
    return model(
        tokens, position_ids=positions, use_cache=False, **_packed_kwargs(lengths, tokens.device), **kwargs
    ).logits


def _separate_logits(model, tokens, lengths):
    return torch.cat(
        [model(part, use_cache=False).logits for part in torch.split(tokens, lengths, dim=1)],
        dim=1,
    )


def _assert_parameter_gradients_equal(actual, expected):
    expected_parameters = dict(expected.named_parameters())
    for name, parameter in actual.named_parameters():
        other = expected_parameters[name]
        assert (parameter.grad is None) == (other.grad is None), name
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, other.grad, atol=2e-5, rtol=2e-4, msg=name)


def _preserve_monkey_patch_globals(monkeypatch):
    from transformers.integrations import flash_attention

    from verl.utils.import_utils import is_trl_available

    # Register existing values so pytest restores global hooks modified by apply_monkey_patch.
    monkeypatch.setattr(flash_attention, "_flash_attention_forward", flash_attention._flash_attention_forward)
    if is_trl_available():
        try:
            from trl.experimental.ppo import AutoModelForCausalLMWithValueHead
        except ImportError:
            from trl import AutoModelForCausalLMWithValueHead

        monkeypatch.setattr(
            AutoModelForCausalLMWithValueHead, "state_dict", AutoModelForCausalLMWithValueHead.state_dict
        )


def _audio_model(monkeypatch):
    monkeypatch.syspath_prepend(str(AUDIO_SRC))
    audio = pytest.importorskip("hf_qwen35_audio", exc_type=ImportError)
    kwargs = _text_config().to_dict()
    kwargs.pop("model_type", None)
    kwargs["audio_processor"] = {
        "name": "flash",
        "config": {
            "input_size": 8,
            "hidden_size": 16,
            "num_attention_heads": 2,
            "num_hidden_layers": 1,
            "intermediate_size": 32,
            "rope_theta": 10000.0,
            "frontend_type": "temporal_conv",
            "frontend_window_size": 2,
        },
    }
    config = audio.Qwen3_5AudioConfig(**kwargs)
    config._attn_implementation = "eager"
    torch.manual_seed(7)
    with _torch_kernels_only():
        model = audio.Qwen3_5AudioForCausalLM(config).eval()
    assert model.config.model_type == "qwen3_5_audio"
    assert isinstance(model.model, native.Qwen3_5TextModel)
    return model


def test_native_unpatched_model_reproduces_cross_sample_state_leakage():
    model = _model()
    lengths = [5, 4]
    tokens, positions = _tokens(lengths)
    changed = tokens.clone()
    changed[:, : lengths[0]] += 17

    with torch.no_grad():
        separate = _separate_logits(model, tokens, lengths)
        # Even with cu_seqlens supplied, the native decoder drops it before the GatedDeltaNet.
        packed = _packed(model, tokens, positions, lengths)
        changed_packed = _packed(model, changed, positions, lengths)

    assert (packed[:, lengths[0] :] - separate[:, lengths[0] :]).abs().max() > 1e-4
    assert (packed[:, lengths[0] :] - changed_packed[:, lengths[0] :]).abs().max() > 1e-4


@pytest.mark.parametrize("lengths", [[1, 1, 1], [5, 4], [63, 3], [65, 2]])
def test_packed_logits_match_independent_samples_including_full_attention(monkeypatch, lengths):
    model = _model()
    tokens, positions = _tokens(lengths)
    with torch.no_grad():
        expected = _separate_logits(model, tokens, lengths)
        _install(monkeypatch)
        actual = _packed(model, tokens, positions, lengths)

    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


def test_four_axis_position_ids_match_independent_samples(monkeypatch):
    model = _model()
    lengths = [3, 5]
    tokens, positions = _tokens(lengths)
    four_axis = positions.unsqueeze(0).expand(4, -1, -1).clone()
    with torch.no_grad():
        expected = _separate_logits(model, tokens, lengths)
        _install(monkeypatch)
        actual = _packed(model, tokens, four_axis, lengths)

    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


def test_changing_previous_sample_cannot_change_later_sample_logits(monkeypatch):
    model = _model()
    _install(monkeypatch)
    lengths = [5, 4]
    tokens, positions = _tokens(lengths)
    changed = tokens.clone()
    changed[:, : lengths[0]] += 17
    with torch.no_grad():
        actual = _packed(model, tokens, positions, lengths)
        changed_actual = _packed(model, changed, positions, lengths)

    torch.testing.assert_close(actual[:, lengths[0] :], changed_actual[:, lengths[0] :], atol=0, rtol=0)


def test_later_sample_loss_has_zero_gradient_to_previous_sample_inputs(monkeypatch):
    model = _model().train()
    _install(monkeypatch)
    lengths = [5, 4]
    _, positions = _tokens(lengths)
    embeddings = torch.randn(1, sum(lengths), model.config.hidden_size, requires_grad=True)

    logits = model(inputs_embeds=embeddings, position_ids=positions, use_cache=False, **_packed_kwargs(lengths)).logits
    logits[:, lengths[0] :].square().sum().backward()

    assert embeddings.grad is not None
    torch.testing.assert_close(
        embeddings.grad[:, : lengths[0]], torch.zeros_like(embeddings.grad[:, : lengths[0]]), atol=0, rtol=0
    )
    assert embeddings.grad[:, lengths[0] :].abs().max() > 0


def test_packed_parameter_gradients_match_sum_of_independent_sample_losses(monkeypatch):
    separate = _model().train()
    packed = _model().train()
    lengths = [5, 4]
    tokens, positions = _tokens(lengths)

    _separate_logits(separate, tokens, lengths).square().sum().backward()
    _install(monkeypatch)
    _packed(packed, tokens, positions, lengths).square().sum().backward()

    _assert_parameter_gradients_equal(packed, separate)


def test_grouped_value_heads_preserve_packed_outputs_and_gradients(monkeypatch):
    separate = _model(linear_num_value_heads=4).train()
    packed = _model(linear_num_value_heads=4).train()
    lengths = [3, 5]
    tokens, positions = _tokens(lengths)
    expected_logits = _separate_logits(separate, tokens, lengths)
    expected_logits.square().sum().backward()
    _install(monkeypatch)
    actual_logits = _packed(packed, tokens, positions, lengths)
    actual_logits.square().sum().backward()

    torch.testing.assert_close(actual_logits, expected_logits, atol=2e-6, rtol=2e-5)
    _assert_parameter_gradients_equal(packed, separate)


def test_projections_run_once_over_the_whole_packed_buffer(monkeypatch):
    model = _model()
    _install(monkeypatch)
    linear_attention = model.model.layers[0].linear_attn
    calls = []
    handles = []

    def record(name):
        def hook(module, args, output):
            calls.append((name, args[0].shape))

        return hook

    projections = ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"]
    for name in projections:
        handles.append(getattr(linear_attention, name).register_forward_hook(record(name)))
    lengths = [1, 5, 3]
    tokens, positions = _tokens(lengths)
    try:
        with torch.no_grad():
            _packed(model, tokens, positions, lengths)
    finally:
        for handle in handles:
            handle.remove()

    assert [name for name, _ in calls] == projections
    assert calls[0][1][:2] == (1, 9)


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_gradient_checkpoint_recomputation_keeps_sample_boundaries(monkeypatch, use_reentrant):
    expected = _model().train()
    actual = _model().train()
    _install(monkeypatch)
    actual.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    lengths = [5, 4]
    tokens, positions = _tokens(lengths)

    expected_logits = _packed(expected, tokens, positions, lengths)
    actual_logits = _packed(actual, tokens, positions, lengths)
    expected_logits.square().sum().backward()
    actual_logits.square().sum().backward()

    torch.testing.assert_close(actual_logits, expected_logits, atol=2e-6, rtol=2e-5)
    _assert_parameter_gradients_equal(actual, expected)


def test_padded_batch_preserves_original_model_behavior(monkeypatch):
    model = _model()
    tokens = torch.tensor([[0, 0, 1, 2, 3], [4, 5, 6, 7, 8]])
    mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
    positions = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
    with torch.no_grad():
        expected = model(tokens, attention_mask=mask, position_ids=positions, use_cache=False).logits
        _install(monkeypatch)
        actual = model(tokens, attention_mask=mask, position_ids=positions, use_cache=False).logits

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_normal_single_sequence_cache_prefill_and_decode_preserve_original_behavior(monkeypatch):
    model = _model()
    tokens = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        expected = model(tokens, use_cache=True)
        expected_next = model(torch.tensor([[5]]), past_key_values=expected.past_key_values, use_cache=True)
        _install(monkeypatch)
        actual = model(tokens, use_cache=True)
        actual_next = model(torch.tensor([[5]]), past_key_values=actual.past_key_values, use_cache=True)

    torch.testing.assert_close(actual.logits, expected.logits, atol=0, rtol=0)
    torch.testing.assert_close(actual_next.logits, expected_next.logits, atol=0, rtol=0)


def test_packed_cache_is_explicitly_rejected(monkeypatch):
    model = _model()
    _install(monkeypatch)
    lengths = [3, 4]
    tokens, positions = _tokens(lengths)
    with pytest.raises((ValueError, RuntimeError, NotImplementedError), match="[Cc]ache"):
        model(tokens, position_ids=positions, use_cache=True, **_packed_kwargs(lengths))


def test_fast_kernel_calls_receive_convolution_and_recurrent_boundaries(monkeypatch):
    # These stubs verify argument plumbing only. Numerical isolation is checked above with the
    # real native Torch decoder, and on CUDA by test_cuda_fast_kernels_match_independent_samples.
    observed = {}

    def conv(*, x, weight, bias, activation, seq_idx):
        observed["seq_idx"] = seq_idx.clone()
        return x

    def delta(query, key, value, *, cu_seqlens=None, **kwargs):
        observed["cu_seqlens"] = cu_seqlens.clone()
        observed["initial_state"] = kwargs["initial_state"]
        observed["output_final_state"] = kwargs["output_final_state"]
        return torch.zeros_like(value), None

    monkeypatch.setattr(native, "causal_conv1d_fn", conv)
    monkeypatch.setattr(native, "chunk_gated_delta_rule", delta)
    monkeypatch.setattr(native, "FusedRMSNormGated", None)
    model = _model(use_fast_kernels=True)
    _install(monkeypatch)
    lengths = [2, 3, 1]
    tokens, positions = _tokens(lengths)
    with torch.no_grad():
        _packed(model, tokens, positions, lengths)

    torch.testing.assert_close(observed["seq_idx"], torch.tensor([[0, 0, 1, 1, 1, 2]], dtype=torch.int32))
    torch.testing.assert_close(observed["cu_seqlens"], torch.tensor([0, 2, 5, 6], dtype=torch.int32))
    assert observed["initial_state"] is None
    assert observed["output_final_state"] is False


@pytest.mark.parametrize("use_remove_padding", [False, True])
def test_apply_monkey_patch_fixes_audio_model_only_when_packing(monkeypatch, use_remove_padding):
    from verl.models.transformers.monkey_patch import apply_monkey_patch, supports_packed_cu_seqlens

    _preserve_monkey_patch_globals(monkeypatch)
    model = _audio_model(monkeypatch)
    lengths = [3, 4]
    tokens, positions = _tokens(lengths)
    assert supports_packed_cu_seqlens(model) is False
    with torch.no_grad():
        independent = _separate_logits(model, tokens, lengths)
        unpatched = _packed(model, tokens, positions, lengths)
        apply_monkey_patch(model, use_remove_padding=use_remove_padding, use_fused_kernels=False)
        actual = _packed(model, tokens, positions, lengths)

    assert supports_packed_cu_seqlens(model) is use_remove_padding
    if use_remove_padding:
        assert native.Qwen3_5DecoderLayer.forward is qwen3_5_decoder_layer_forward
        assert native.Qwen3_5GatedDeltaNet.forward._verl_packed is True
        torch.testing.assert_close(actual, independent, atol=2e-6, rtol=2e-5)
    else:
        torch.testing.assert_close(actual, unpatched, atol=0, rtol=0)
        assert (actual[:, lengths[0] :] - independent[:, lengths[0] :]).abs().max() > 1e-4


def test_apply_monkey_patch_is_idempotent_and_preserves_state_dict_keys(monkeypatch):
    from verl.models.transformers.monkey_patch import apply_monkey_patch

    _preserve_monkey_patch_globals(monkeypatch)
    model = _audio_model(monkeypatch)
    original_keys = set(model.state_dict())
    lengths = [3, 4]
    tokens, positions = _tokens(lengths)
    apply_monkey_patch(model, use_remove_padding=True, use_fused_kernels=False)
    with torch.no_grad():
        expected = _packed(model, tokens, positions, lengths)
    apply_monkey_patch(model, use_remove_padding=True, use_fused_kernels=False)
    with torch.no_grad():
        actual = _packed(model, tokens, positions, lengths)

    assert set(model.state_dict()) == original_keys
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_supports_packed_cu_seqlens_follows_wrappers_and_falls_back_to_signature():
    from verl.models.transformers.monkey_patch import supports_packed_cu_seqlens

    class _NoCuSeqlens(torch.nn.Module):
        def forward(self, input_ids, **kwargs):
            return input_ids

    class _ExplicitCuSeqlens(torch.nn.Module):
        def forward(self, input_ids, cu_seqlens=None):
            return input_ids

    assert supports_packed_cu_seqlens(_NoCuSeqlens()) is False
    assert supports_packed_cu_seqlens(_ExplicitCuSeqlens()) is True

    patched = _NoCuSeqlens()
    patched._verl_accepts_packed_cu_seqlens = True
    assert supports_packed_cu_seqlens(patched) is True
    # PEFT-style wrappers (PeftModel.base_model.model) must still resolve the flag.
    assert supports_packed_cu_seqlens(SimpleNamespace(model=patched)) is True
    assert supports_packed_cu_seqlens(SimpleNamespace(base_model=SimpleNamespace(model=patched))) is True


def test_engine_passes_cu_seqlens_to_patched_audio_model_and_isolates_sequences(monkeypatch):
    from tensordict import TensorDict

    from verl.models.transformers.monkey_patch import apply_monkey_patch, supports_packed_cu_seqlens
    from verl.utils import tensordict_utils as tu
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    _preserve_monkey_patch_globals(monkeypatch)
    model = _audio_model(monkeypatch)
    apply_monkey_patch(model, use_remove_padding=True, use_fused_kernels=False)

    engine = FSDPEngineWithLMHead.__new__(FSDPEngineWithLMHead)
    engine.use_remove_padding = True
    engine.use_fused_kernels = False
    engine.use_ulysses_sp = False
    engine.ulysses_sequence_parallel_size = 1
    engine.pad_to_length = False
    engine.pad_to_length_bucket = 1
    engine.pass_packed_cu_seqlens = supports_packed_cu_seqlens(model)
    engine.model_config = SimpleNamespace(use_fused_kernels=False)
    assert engine.pass_packed_cu_seqlens is True

    generator = torch.Generator().manual_seed(0)
    seq_a1 = torch.randint(1, 50, (8,), generator=generator)
    seq_a2 = torch.randint(1, 50, (8,), generator=generator)
    seq_b = torch.randint(1, 50, (6,), generator=generator)

    def _pack(seq_a):
        td = TensorDict(
            {
                "input_ids": torch.nested.as_nested_tensor([seq_a, seq_b], layout=torch.jagged),
                "position_ids": torch.nested.as_nested_tensor([torch.arange(8), torch.arange(6)], layout=torch.jagged),
            },
            batch_size=[2],
        )
        tu.assign_non_tensor(td, use_remove_padding=True, temperature=1.0)
        model_inputs, _ = engine.prepare_model_inputs(td)
        return model_inputs

    inputs_1 = _pack(seq_a1)
    inputs_2 = _pack(seq_a2)
    assert torch.equal(inputs_1["cu_seqlens"].to(torch.int32), torch.tensor([0, 8, 14], dtype=torch.int32))
    assert "cu_seqlens_cpu" in inputs_1
    with torch.no_grad():
        logits_b1 = model(**inputs_1, use_cache=False).logits[:, 8:]
        logits_b2 = model(**inputs_2, use_cache=False).logits[:, 8:]
        expected_b = model(seq_b.unsqueeze(0), use_cache=False).logits

    torch.testing.assert_close(logits_b1, logits_b2, atol=0, rtol=0)
    torch.testing.assert_close(logits_b1, expected_b, atol=2e-6, rtol=2e-5)


def test_cuda_fast_kernels_match_independent_samples(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("FLA regression requires an Ampere or newer GPU")
    if native.causal_conv1d_fn is None or native.chunk_gated_delta_rule is None:
        pytest.skip("Both FLA and causal-conv1d kernels are required")

    model = _model(
        use_fast_kernels=True,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        dtype=torch.bfloat16,
    ).to(device="cuda", dtype=torch.bfloat16)
    lengths = [63, 66]
    tokens, positions = _tokens(lengths)
    tokens, positions = tokens.cuda(), positions.cuda()
    with torch.no_grad():
        expected = _separate_logits(model, tokens, lengths)
        _install(monkeypatch)
        actual = _packed(model, tokens, positions, lengths)
        changed = tokens.clone()
        changed[:, : lengths[0]] = (changed[:, : lengths[0]] + 17) % 63
        changed_actual = _packed(model, changed, positions, lengths)

    torch.testing.assert_close(actual, expected, atol=3e-3, rtol=3e-2)
    torch.testing.assert_close(actual[:, lengths[0] :], changed_actual[:, lengths[0] :], atol=0, rtol=0)
    model.train()
    embeddings = model.get_input_embeddings()(tokens).detach().requires_grad_()
    logits = model(
        inputs_embeds=embeddings, position_ids=positions, use_cache=False, **_packed_kwargs(lengths, "cuda")
    ).logits
    logits[:, lengths[0] :].float().square().sum().backward()
    assert torch.count_nonzero(embeddings.grad[:, : lengths[0]]) == 0
    assert torch.count_nonzero(embeddings.grad[:, lengths[0] :]) > 0
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
