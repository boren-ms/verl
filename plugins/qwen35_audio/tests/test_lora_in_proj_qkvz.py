"""LoRA on the Qwen3.5 linear-attention ``in_proj_qkv`` reaches vLLM's packed ``in_proj_qkvz``.

The 2b student (24 layers, full_attention_interval=4 -> 18 GatedDeltaNet + 6 full-attention
layers) trains LoRA on 132 HF modules. Before the fix the plugin excluded ``in_proj_qkvz`` from
LoRA wrapping, so the 18 ``in_proj_qkv`` deltas were silently dropped (114 of 132 applied).
"""

import re

import pytest
import torch
from vllm_qwen35_audio.plugin import expand_packed_lora_groups, filter_supported_lora_modules

NUM_LAYERS = 24
FULL_ATTENTION_INTERVAL = 4
# PR #49 / v2611_dev base.yaml actor LoRA target regex
TRAIN_TARGET = r"model.layers.*(gate_proj|up_proj|down_proj|q_proj|k_proj|v_proj|o_proj|in_proj_qkv|out_proj).*"
PACKED = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "gate_up_proj": ["gate_proj", "up_proj"],
    "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
    "in_proj_ba": ["in_proj_b", "in_proj_a"],
}
OLD_EXCLUDED = ("in_proj_qkvz", "in_proj_ba", "conv1d")


def _is_full_attention(i: int) -> bool:
    return (i + 1) % FULL_ATTENTION_INTERVAL == 0


def _hf_linear_modules() -> list[str]:
    """HF linear module names of the language model (training side)."""
    names = []
    for i in range(NUM_LAYERS):
        p = f"model.layers.{i}"
        if _is_full_attention(i):
            names += [f"{p}.self_attn.{x}" for x in ("q_proj", "k_proj", "v_proj", "o_proj")]
        else:
            names += [
                f"{p}.linear_attn.{x}" for x in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")
            ]
        names += [f"{p}.mlp.{x}" for x in ("gate_proj", "up_proj", "down_proj")]
    return names


def _vllm_linear_modules() -> list[str]:
    """vLLM (packed) linear module names of the language model."""
    names = []
    for i in range(NUM_LAYERS):
        p = f"language_model.model.layers.{i}"
        if _is_full_attention(i):
            names += [f"{p}.self_attn.qkv_proj", f"{p}.self_attn.o_proj"]
        else:
            names += [f"{p}.linear_attn.{x}" for x in ("in_proj_qkvz", "in_proj_ba", "conv1d", "out_proj")]
        names += [f"{p}.mlp.gate_up_proj", f"{p}.mlp.down_proj"]
    return names


def _adapter_modules() -> list[str]:
    """Trained adapter modules, renamed like ``hf_to_vllm_mapper`` (model.layers. -> language_model.model.layers.)."""
    trained = [n for n in _hf_linear_modules() if re.match(TRAIN_TARGET, n)]
    return ["language_model." + n for n in trained]


def _wrapped(supported_suffixes: list[str]) -> list[str]:
    return [n for n in _vllm_linear_modules() if n.rpartition(".")[2] in supported_suffixes]


def _applied(adapter: list[str], wrapped: list[str]) -> list[str]:
    """Adapter modules that land on a wrapper (directly or through a packed owner)."""
    wrapped = set(wrapped)
    owners = {sub: owner for owner, subs in PACKED.items() for sub in subs}
    out = []
    for name in adapter:
        parent, _, leaf = name.rpartition(".")
        if name in wrapped or f"{parent}.{owners.get(leaf)}" in wrapped:
            out.append(name)
    return out


def _all_suffixes() -> list[str]:
    return sorted({n.rpartition(".")[2] for n in _vllm_linear_modules()})


def test_trained_module_set_is_132_with_18_linear_attention_in_proj_qkv():
    adapter = _adapter_modules()
    assert len(adapter) == 132
    assert sum(n.endswith(".in_proj_qkv") for n in adapter) == 18
    assert sum(n.endswith(".linear_attn.out_proj") for n in adapter) == 18


def test_all_132_adapter_modules_reach_a_vllm_lora_layer():
    supported = filter_supported_lora_modules(_all_suffixes())
    assert "in_proj_qkvz" in supported
    assert "in_proj_ba" not in supported and "conv1d" not in supported
    adapter = _adapter_modules()
    assert len(_applied(adapter, _wrapped(supported))) == 132


def test_old_exclusion_dropped_exactly_the_18_in_proj_qkv():
    old_supported = [m for m in _all_suffixes() if m not in OLD_EXCLUDED]
    adapter = _adapter_modules()
    applied = _applied(adapter, _wrapped(old_supported))
    assert len(applied) == 114
    assert sorted(set(adapter) - set(applied)) == sorted(n for n in adapter if n.endswith(".in_proj_qkv"))


def test_fail_closed_check_agrees_with_the_module_sets():
    vllm_utils = pytest.importorskip("verl.utils.vllm.utils")
    adapter = _adapter_modules()
    supported = filter_supported_lora_modules(_all_suffixes())
    assert vllm_utils.unwrapped_lora_modules(adapter, _wrapped(supported), PACKED) == []
    old_supported = [m for m in _all_suffixes() if m not in OLD_EXCLUDED]
    dropped = vllm_utils.unwrapped_lora_modules(adapter, _wrapped(old_supported), PACKED)
    assert dropped == sorted(n for n in adapter if n.endswith(".in_proj_qkv"))
    # a module with no wrapper at all (here: a target outside the supported set) is reported, not ignored
    extra = "language_model.model.layers.0.linear_attn.in_proj_b"
    assert vllm_utils.unwrapped_lora_modules(adapter + [extra], _wrapped(supported), PACKED) == [extra]


K, V, R, H = 4, 6, 3, 5  # key_dim, value_dim, rank, hidden (tiny stand-ins for 2048/2048/320/2048)
SIZES = [K, K, V, V]  # in_proj_qkvz output_sizes: q, k, v, z


def test_qkv_lora_maps_to_the_qkv_slices_and_z_slice_stays_empty():
    a = torch.randn(R, H)
    b = torch.randn(2 * K + V, R)
    out_a, out_b = expand_packed_lora_groups(SIZES, [a, None], [b, None])
    assert len(out_a) == len(out_b) == 4
    assert all(x is a for x in out_a[:3]) and out_a[3] is None
    assert out_b[3] is None
    # concatenating the q/k/v slices reproduces the HF in_proj_qkv lora_b rows in order
    assert torch.equal(torch.cat(out_b[:3]), b)
    # the per-slice delta B_i @ A equals the matching rows of the full in_proj_qkv delta
    full = b @ a
    rows = 0
    for i, size in enumerate(SIZES[:3]):
        assert torch.equal(out_b[i] @ out_a[i], full[rows : rows + size])
        rows += size


def test_both_groups_present_matches_vllm_expansion():
    a_qkv, a_z = torch.randn(R, H), torch.randn(R, H)
    b_qkv, b_z = torch.randn(2 * K + V, R), torch.randn(V, R)
    out_a, out_b = expand_packed_lora_groups(SIZES, [a_qkv, a_z], [b_qkv, b_z])
    assert out_a == [a_qkv, a_qkv, a_qkv, a_z]
    assert torch.equal(torch.cat(out_b), torch.cat([b_qkv, b_z]))


def test_only_z_lora_present():
    a_z, b_z = torch.randn(R, H), torch.randn(V, R)
    out_a, out_b = expand_packed_lora_groups(SIZES, [None, a_z], [None, b_z])
    assert out_a == [None, None, None, a_z]
    assert out_b[:3] == [None, None, None] and torch.equal(out_b[3], b_z)


def test_no_group_present_gives_all_empty_slices():
    assert expand_packed_lora_groups(SIZES, [None, None], [None, None]) == ([None] * 4, [None] * 4)


def test_mismatched_rows_raise():
    with pytest.raises(ValueError):
        expand_packed_lora_groups(SIZES, [torch.randn(R, H), None], [torch.randn(2 * K + V + 1, R), None])


def test_more_than_one_absent_group_among_present_ones_raises():
    a, b = torch.randn(R, H), torch.randn(K, R)
    with pytest.raises(ValueError):
        expand_packed_lora_groups([K, K, K], [None, a, None], [None, b, None])
