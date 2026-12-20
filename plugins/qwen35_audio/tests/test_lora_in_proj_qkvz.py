"""Unit tests of ``expand_packed_lora_groups`` (Qwen3.5-Audio in_proj_qkvz = [in_proj_qkv, in_proj_z] -> q, k, v, z).

The real vLLM LoRA manager / loader wiring (132 trained modules on 96 wrappers, TP, fail-closed loader)
is covered by ``test_lora_manager_wiring.py``.
"""

import pytest
import torch
from torch import nn
from vllm_qwen35_audio.plugin import (
    enable_split_qkvz_lora,
    expand_packed_lora_groups,
    filter_supported_lora_modules,
)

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


# ------------------------------------------------------------------ in_proj_qkvz gate (one negative per condition)

GOOD_MAPPING = {"in_proj_qkvz": ["in_proj_qkv", "in_proj_z"], "in_proj_ba": ["in_proj_b", "in_proj_a"]}
SUPPORTED = ["in_proj_qkvz", "in_proj_ba", "conv1d", "out_proj", "qkv_proj"]


class _Linear(nn.Module):
    def __init__(self, n_slices):
        super().__init__()
        self.output_sizes = [K] * n_slices


def _model(cls_name="Qwen3_5AudioForCausalLM", mapping=None, slices=(4, 4)):
    cls = type(cls_name, (nn.Module,), {"packed_modules_mapping": GOOD_MAPPING if mapping is None else mapping})
    model = cls()
    model.layers = nn.ModuleList()
    for n in slices:
        layer = nn.Module()
        layer.in_proj_qkvz = _Linear(n)
        model.layers.append(layer)
    return model


def _marked(model):
    return [getattr(layer.in_proj_qkvz, "_qwen35_audio_split_qkvz_lora", False) for layer in model.layers]


def test_gate_accepts_qwen35_audio_and_subclass_and_marks_every_layer():
    model = _model()
    assert enable_split_qkvz_lora(model) and _marked(model) == [True, True]
    sub = type("Tiny", (type(_model()),), {})()
    sub.layers = nn.ModuleList([nn.Module()])
    sub.layers[0].in_proj_qkvz = _Linear(4)
    assert enable_split_qkvz_lora(sub)
    assert "in_proj_qkvz" in filter_supported_lora_modules(SUPPORTED, _model())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cls_name": "Qwen3NextForCausalLM"},  # other model
        {"mapping": {"in_proj_qkvz": ["in_proj_z", "in_proj_qkv"]}},  # reversed mapping
        {"mapping": {"in_proj_qkvz": ["in_proj_qkvz"]}},  # Qwen3-Next style single name
        {"mapping": {}},  # no mapping
        {"slices": (1, 1)},  # interleaved single slice
        {"slices": (3, 3)},
        {"slices": (4, 1)},  # mixed legal / illegal layers: reject all, mark none
        {"slices": ()},  # no in_proj_qkvz layer
    ],
)
def test_gate_rejects_and_leaves_no_marks(kwargs):
    model = _model(**kwargs)
    assert not enable_split_qkvz_lora(model)
    assert not any(_marked(model))
    kept = filter_supported_lora_modules(SUPPORTED, _model(**kwargs))
    assert kept == ["out_proj", "qkv_proj"]


def test_default_filter_without_model_excludes_all_gdn_projections():
    assert filter_supported_lora_modules(SUPPORTED) == ["out_proj", "qkv_proj"]
