"""Unit tests of ``expand_packed_lora_groups`` (Qwen3.5-Audio in_proj_qkvz = [in_proj_qkv, in_proj_z] -> q, k, v, z).

The real vLLM LoRA manager / loader wiring (132 trained modules on 96 wrappers, TP, fail-closed loader)
is covered by ``test_lora_manager_wiring.py``.
"""

import pytest
import torch
from vllm_qwen35_audio.plugin import expand_packed_lora_groups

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
