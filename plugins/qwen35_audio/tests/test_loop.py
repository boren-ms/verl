"""Loop (shared-layer) decoder: equivalence, LoRA reconstruction and per-depth state."""

import pytest
import torch
from torch import nn

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen3_5ForCausalLM"):
    pytest.skip("needs a Transformers build with native Qwen3.5", allow_module_level=True)

import hf_qwen35_audio.modeling_qwen3_5_audio as modeling  # noqa: E402
from hf_qwen35_audio import Qwen3_5AudioConfig  # noqa: E402
from hf_qwen35_audio.loop import (  # noqa: E402
    LOOP_DELTA_TARGETS,
    compact_loop_state,
    depth_plan,
    materialize_loop_state,
    paired_group_depth_map,
)

LAYERS = 16
TARGETS = list(LOOP_DELTA_TARGETS)


class _TextOnlyEmbedding(nn.Module):
    """Stand-in for the audio encoder: the loop only changes the decoder."""

    def __init__(self, config, **kwargs):
        super().__init__()

    def forward(self, input_ids, input_embeds=None, wte=None, **kwargs):
        return wte(input_ids), None


@pytest.fixture(autouse=True)
def _text_only(monkeypatch):
    monkeypatch.setattr(modeling, "AudioEmbedding", _TextOnlyEmbedding)


def _config(loop_config=None):
    config = Qwen3_5AudioConfig(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
        audio_processor={"name": "none"},
        embd_layer={"embedding_cls": "audio"},
        attn_output_gate=True,
        eos_token_id=None,
        pad_token_id=0,
    )
    config._attn_implementation = "eager"
    if loop_config is not None:
        config.loop_config = loop_config
    return config


def _loop_config(rank):
    return {"depth_map": paired_group_depth_map(LAYERS), "depth_lora_rank": rank, "depth_lora_targets": TARGETS}


def _model(config, state=None):
    torch.manual_seed(0)
    model = modeling.Qwen3_5AudioForCausalLM(config).float().eval()
    if state is not None:
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not unexpected, unexpected
        assert not [key for key in missing if "rotary" not in key and "inv_freq" not in key], missing
    return model


def _randomize(model):
    torch.manual_seed(1)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "layers." in name:
                parameter.add_(torch.randn_like(parameter) * 0.05)
    return {key: value.clone() for key, value in model.state_dict().items()}


def _tie_pairs(state, keys):
    """Copy group 2k's tensors (whose suffix is selected by ``keys``) onto group 2k+1."""
    state = dict(state)
    for depth, physical in enumerate(paired_group_depth_map(LAYERS)):
        group, position = divmod(depth, 4)
        if group % 2:
            first = (group - 1) * 4 + position
            prefix = f"model.layers.{depth}."
            for name in [n for n in state if n.startswith(prefix)]:
                rest = name[len(prefix) :]
                if keys(rest):
                    state[name] = state[f"model.layers.{first}.{rest}"].clone()
    return state


def _greedy(model, prompt, steps=6):
    output = model.generate(prompt, max_new_tokens=steps, do_sample=False, use_cache=True, pad_token_id=0)
    return output[:, prompt.shape[1] :]


PROMPT = torch.tensor([[5, 17, 3, 44, 9, 61, 2, 30, 8, 11]])


def test_depth_map_pairs_groups():
    depth_map = paired_group_depth_map(32)
    assert depth_map[:8] == [0, 1, 2, 3, 0, 1, 2, 3]
    assert depth_map[24:] == [12, 13, 14, 15, 12, 13, 14, 15]
    assert [repeat for _, repeat in depth_plan({"depth_map": depth_map})][:8] == [0, 0, 0, 0, 1, 1, 1, 1]


def test_r1_matches_original_when_paired_groups_are_equal():
    full = _model(_config())
    state = _tie_pairs(_randomize(full), keys=lambda rest: True)
    full.load_state_dict(state)
    loop = _model(_config(_loop_config(0)), compact_loop_state(state, _loop_config(0), init="first"))
    assert len(loop.model.loop_layers) == LAYERS // 2
    assert not any(".layers." in name for name in loop.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(loop(PROMPT).logits, full(PROMPT).logits, rtol=0, atol=0)
    assert torch.equal(_greedy(loop, PROMPT), _greedy(full, PROMPT))


@pytest.mark.parametrize("init", ["avg", "first", "second"])
def test_r2_full_rank_lora_rebuilds_original_layers(init):
    full = _model(_config())
    # LoRA covers the large projections only; the small tensors (norms, conv1d, A_log,
    # dt_bias, in_proj_a/b) stay shared, so they are tied here.
    targets = {LOOP_DELTA_TARGETS[key] + ".weight" for key in TARGETS}
    state = _tie_pairs(_randomize(full), keys=lambda rest: rest not in targets)
    full.load_state_dict(state)
    config = _loop_config(96)  # >= every target's min(in, out): full rank
    compact = compact_loop_state(state, config, init=init)
    rebuilt = dict(materialize_loop_state(compact.items(), config))
    for name, tensor in state.items():
        torch.testing.assert_close(rebuilt[name], tensor, rtol=1e-5, atol=1e-5)
    loop = _model(_config(config), compact)
    with torch.no_grad():
        torch.testing.assert_close(loop(PROMPT).logits, full(PROMPT).logits, rtol=1e-4, atol=1e-4)
    assert torch.equal(_greedy(loop, PROMPT), _greedy(full, PROMPT))


@pytest.mark.parametrize("rank", [0, 8])
def test_loop_equals_its_materialized_32_depth_model(rank):
    """Distinct paired groups: each depth must keep its own KV/GDN state (and delta)."""
    full = _model(_config())
    state = _randomize(full)
    config = _loop_config(rank)
    compact = compact_loop_state(state, config, init="avg")
    loop = _model(_config(config), compact)
    materialized = _model(_config(), dict(materialize_loop_state(compact.items(), config)))
    with torch.no_grad():
        torch.testing.assert_close(loop(PROMPT).logits, materialized(PROMPT).logits, rtol=1e-5, atol=1e-5)
    assert torch.equal(_greedy(loop, PROMPT, steps=8), _greedy(materialized, PROMPT, steps=8))


def test_cache_slots_are_per_depth():
    config = _loop_config(8)
    full = _model(_config())
    loop = _model(_config(config), compact_loop_state(_randomize(full), config, init="avg"))
    with torch.no_grad():
        cache = loop(PROMPT, use_cache=True).past_key_values
    full_depths = [d for d, kind in enumerate(loop.config.layer_types) if kind == "full_attention"]
    linear_depths = [d for d, kind in enumerate(loop.config.layer_types) if kind == "linear_attention"]
    assert len(full_depths) == 4 and len(linear_depths) == 12
    keys = [cache.layers[d].keys for d in full_depths]
    states = [cache.layers[d].recurrent_states for d in linear_depths]
    assert all(k is not None for k in keys) and all(s is not None for s in states)
    # Depth d and d + 4 run the same physical layer on different inputs.
    assert not torch.equal(keys[0], keys[1])
    assert not torch.equal(_first_tensor(states[0]), _first_tensor(states[3]))


def _first_tensor(state):
    """A cache state's tensor (some Transformers versions keep recurrent states in a dict)."""
    if isinstance(state, dict):
        state = next(value for value in state.values() if isinstance(value, torch.Tensor))
    return state


def _delta_grads(checkpointing):
    config = _loop_config(8)
    full = _model(_config())
    state = compact_loop_state(_randomize(full), config, init="avg")
    torch.manual_seed(2)
    # Nonzero deltas that differ per repeat, so a wrong repeat changes the gradients.
    state = {key: torch.randn_like(value) * 0.05 if ".loop_delta." in key else value for key, value in state.items()}
    loop = _model(_config(config), state)
    if checkpointing:
        loop.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    loop.train()
    loop(PROMPT).logits.square().mean().backward()
    return {name: parameter.grad.clone() for name, parameter in loop.named_parameters() if parameter.grad is not None}


def test_gradient_checkpointing_recomputes_each_depth_with_its_own_repeat():
    plain, checkpointed = _delta_grads(False), _delta_grads(True)
    assert plain.keys() == checkpointed.keys() and any(".loop_delta." in name for name in plain)
    for name, grad in plain.items():
        torch.testing.assert_close(checkpointed[name], grad, rtol=1e-4, atol=1e-6, msg=name)


def test_peft_lora_is_shared_and_depth_deltas_get_gradients():
    peft = pytest.importorskip("peft")
    config = _loop_config(8)
    full = _model(_config())
    loop = _model(_config(config), compact_loop_state(_randomize(full), config, init="avg"))
    wrapped = peft.get_peft_model(
        loop,
        peft.LoraConfig(
            r=4,
            lora_alpha=8,
            target_modules=r"model.loop_layers.*(gate_proj|up_proj|down_proj|q_proj|k_proj|v_proj|o_proj|in_proj_qkv|out_proj).*",
        ),
    )
    lora_a = [name for name, _ in wrapped.named_parameters() if "lora_A" in name]
    # 8 physical layers (6 GDN x 5 targets, 2 full x 7 targets); the 16 depths add none.
    assert len(lora_a) == 6 * 5 + 2 * 7
    for name, parameter in wrapped.named_parameters():
        if ".loop_delta." in name:
            parameter.requires_grad_(True)
    wrapped.train()
    wrapped(PROMPT).logits.square().mean().backward()
    deltas = {n: p.grad for n, p in wrapped.named_parameters() if ".loop_delta." in n and n.endswith(".B")}
    assert deltas and all(grad is not None for grad in deltas.values())
    # Both repeats of a physical layer receive their own gradient.
    grad = next(iter(deltas.values()))
    assert grad[0].abs().sum() > 0 and grad[1].abs().sum() > 0
