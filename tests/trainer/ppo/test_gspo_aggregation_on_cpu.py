# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""CPU coverage for opt-in GSPO aggregation and bitwise legacy compatibility."""

import pytest
import torch

from verl.trainer.ppo.core_algos import compute_policy_loss_gspo
from verl.workers.config.actor import ActorConfig

MODES = ["token-mean", "seq-mean-token-sum", "seq-mean-token-sum-norm"]


def _config(**kwargs):
    return ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        clip_ratio_low=0.0003,
        clip_ratio_high=0.0004,
        **kwargs,
    )


def _legacy_gspo(old, current, advantages, mask, weights, config):
    """Freeze the pre-change GSPO arithmetic, including its sequence-mean reduction."""
    negative_approx_kl = current - old
    seq_lengths = torch.sum(mask, dim=-1).clamp(min=1)
    negative_approx_kl_seq = torch.sum(negative_approx_kl * mask, dim=-1) / seq_lengths
    log_ratio = current - current.detach() + negative_approx_kl_seq.detach().unsqueeze(-1)
    ratio = torch.exp(torch.clamp(log_ratio, max=10.0))
    losses = torch.maximum(
        -advantages * ratio,
        -advantages * torch.clamp(ratio, 1 - config.clip_ratio_low, 1 + config.clip_ratio_high),
    )
    if weights is not None:
        losses = losses * weights
    lengths = torch.sum(mask, dim=-1)
    sequence_losses = torch.sum(losses * mask, dim=-1) / (lengths + 1e-8)
    return (
        torch.sum(sequence_losses * (lengths > 0).float())
        / config.global_batch_info["global_batch_size"]
        * config.global_batch_info["dp_size"]
    )


@pytest.mark.parametrize("mode", ["seq-mean-token-mean", *MODES])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_default_off_is_bitwise_legacy(mode, weighted, dtype):
    generator = torch.Generator().manual_seed(73)
    old = torch.randn(4, 7, generator=generator, dtype=dtype)
    current = (old + torch.tensor([0.002, -0.002, 0.0001, 0.0], dtype=dtype)[:, None]).requires_grad_()
    reference = current.detach().clone().requires_grad_()
    advantages = torch.randn(4, 7, generator=generator, dtype=dtype)
    mask = torch.arange(7)[None, :] < torch.tensor([7, 3, 5, 0])[:, None]
    weights = torch.rand(4, 7, generator=generator, dtype=dtype) if weighted else None
    config = _config()
    assert config.gspo_respect_loss_agg_mode is False
    config.global_batch_info.update(dp_size=2, global_batch_size=6, batch_num_tokens=30)

    actual, _ = compute_policy_loss_gspo(old, current, advantages, mask, mode, config, weights)
    expected = _legacy_gspo(old, reference, advantages, mask, weights, config)

    assert torch.equal(actual, expected)
    assert torch.equal(torch.autograd.grad(actual, current)[0], torch.autograd.grad(expected, reference)[0])


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("width", [7, 11])
def test_enabled_modes_follow_global_aggregation_definitions(mode, width):
    mask = torch.arange(width)[None, :] < torch.tensor([7, 3, 5, 0])[:, None]
    old = torch.zeros(4, width, dtype=torch.float64)
    current = old.clone().requires_grad_()
    reference = old.clone().requires_grad_()
    advantages = torch.arange(4 * width, dtype=torch.float64).reshape(4, width) / 10 - 2
    weights = torch.linspace(0.5, 1.5, 4, dtype=torch.float64)[:, None].expand_as(old)
    config = _config(gspo_respect_loss_agg_mode=True, loss_scale_factor=768)
    config.global_batch_info.update(
        dp_size=2, batch_num_tokens=30, global_batch_size=6, loss_scale_factor=config.loss_scale_factor
    )

    actual, _ = compute_policy_loss_gspo(old, current, advantages, mask, mode, config, weights)
    # old == current: the ratio is one, with derivative one for each unmasked log-prob.
    token_losses = -advantages * torch.exp(reference - reference.detach()) * weights
    if mode == "token-mean":
        expected = (token_losses * mask).sum() / 30 * 2
    else:
        expected = (token_losses * mask).sum(dim=-1).sum() / 6 * 2
        if mode == "seq-mean-token-sum-norm":
            expected = expected / 768

    torch.testing.assert_close(actual, expected, rtol=1e-14, atol=1e-14)
    torch.testing.assert_close(
        torch.autograd.grad(actual, current)[0],
        torch.autograd.grad(expected, reference)[0],
        rtol=1e-14,
        atol=1e-14,
    )


@pytest.mark.parametrize("batch_num_tokens", [0, None])
def test_enabled_token_mean_empty_global_mask_is_finite_zero(batch_num_tokens):
    current = torch.zeros(2, 3, requires_grad=True)
    config = _config(gspo_respect_loss_agg_mode=True)
    config.global_batch_info.update(batch_num_tokens=batch_num_tokens, global_batch_size=2)

    loss, _ = compute_policy_loss_gspo(
        current.detach(), current, torch.ones_like(current), torch.zeros_like(current), "token-mean", config
    )

    assert torch.equal(loss, torch.tensor(0.0))
    assert torch.equal(torch.autograd.grad(loss, current)[0], torch.zeros_like(current))
