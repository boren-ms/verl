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

"""CPU coverage for GSPO and the token-mean aggregated GSPO variant."""

import pytest
import torch

import verl.utils.torch_functional as verl_F
from verl.trainer.ppo.core_algos import (
    agg_loss,
    compute_policy_loss_gspo,
    compute_policy_loss_gspo_tokmean,
    get_policy_loss_fn,
)
from verl.workers.config.actor import ActorConfig, PolicyLossConfig

CLIP_LOW = 0.0003
CLIP_HIGH = 0.0004


def _actor_config(loss_mode: str, global_batch_info=None) -> ActorConfig:
    config = ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        clip_ratio=0.2,
        clip_ratio_low=CLIP_LOW,
        clip_ratio_high=CLIP_HIGH,
        loss_agg_mode="token-mean",
        policy_loss=PolicyLossConfig(loss_mode=loss_mode),
    )
    if global_batch_info:
        config.global_batch_info.update(global_batch_info)
    return config


def _reference_gspo(old_log_prob, log_prob, advantages, response_mask, config):
    """Frozen copy of the pre-refactor GSPO implementation (seq-mean-token-mean hardcoded)."""
    negative_approx_kl = log_prob - old_log_prob
    seq_lengths = torch.sum(response_mask, dim=-1).clamp(min=1)
    negative_approx_kl_seq = torch.sum(negative_approx_kl * response_mask, dim=-1) / seq_lengths
    log_seq_importance_ratio = log_prob - log_prob.detach() + negative_approx_kl_seq.detach().unsqueeze(-1)
    log_seq_importance_ratio = torch.clamp(log_seq_importance_ratio, max=10.0)
    seq_importance_ratio = torch.exp(log_seq_importance_ratio)
    pg_losses1 = -advantages * seq_importance_ratio
    pg_losses2 = -advantages * torch.clamp(seq_importance_ratio, 1 - CLIP_LOW, 1 + CLIP_HIGH)
    pg_losses = torch.maximum(pg_losses1, pg_losses2)
    pg_loss = agg_loss(
        loss_mat=pg_losses, loss_mask=response_mask, loss_agg_mode="seq-mean-token-mean", **config.global_batch_info
    )
    pg_clipfrac = verl_F.masked_mean(torch.gt(pg_losses2, pg_losses1).float(), response_mask)
    ppo_kl = verl_F.masked_mean(-negative_approx_kl, response_mask)
    return pg_loss, pg_losses, {"actor/pg_clipfrac": pg_clipfrac.item(), "actor/ppo_kl": ppo_kl.item()}


def _inputs(seed=0):
    gen = torch.Generator().manual_seed(seed)
    batch, length = 5, 9
    old_log_prob = -torch.rand(batch, length, generator=gen)
    log_prob = (old_log_prob + 0.002 * torch.randn(batch, length, generator=gen)).requires_grad_(True)
    advantages = torch.randn(batch, 1, generator=gen).expand(batch, length).clone()
    lengths = torch.tensor([1, 3, 9, 6, 2])
    response_mask = (torch.arange(length).unsqueeze(0) < lengths.unsqueeze(1)).float()
    return old_log_prob, log_prob, advantages, response_mask


def test_gspo_tokmean_is_registered():
    assert get_policy_loss_fn("gspo_tokmean") is compute_policy_loss_gspo_tokmean
    assert get_policy_loss_fn("gspo") is compute_policy_loss_gspo


@pytest.mark.parametrize("loss_agg_mode", ["seq-mean-token-mean", "token-mean"])
def test_gspo_matches_pre_refactor_bitwise(loss_agg_mode):
    old_log_prob, log_prob, advantages, response_mask = _inputs()
    config = _actor_config("gspo")

    loss, metrics = compute_policy_loss_gspo(
        old_log_prob, log_prob, advantages, response_mask, loss_agg_mode=loss_agg_mode, config=config
    )
    (grad,) = torch.autograd.grad(loss, log_prob)

    ref_log_prob = log_prob.detach().clone().requires_grad_(True)
    ref_loss, _, ref_metrics = _reference_gspo(old_log_prob, ref_log_prob, advantages, response_mask, config)
    (ref_grad,) = torch.autograd.grad(ref_loss, ref_log_prob)

    assert torch.equal(loss, ref_loss)
    assert torch.equal(grad, ref_grad)
    assert metrics["actor/pg_clipfrac"] == ref_metrics["actor/pg_clipfrac"]
    assert metrics["actor/ppo_kl"] == ref_metrics["actor/ppo_kl"]


def test_gspo_tokmean_matches_manual_token_mean():
    old_log_prob, log_prob, advantages, response_mask = _inputs(seed=1)
    config = _actor_config("gspo_tokmean")

    loss, metrics = compute_policy_loss_gspo_tokmean(
        old_log_prob, log_prob, advantages, response_mask, loss_agg_mode="token-mean", config=config
    )
    _, pg_losses, ref_metrics = _reference_gspo(old_log_prob, log_prob, advantages, response_mask, config)
    expected = (pg_losses * response_mask).sum() / response_mask.sum()
    torch.testing.assert_close(loss, expected)
    assert metrics["actor/pg_clipfrac"] == ref_metrics["actor/pg_clipfrac"]

    # Token-mean weights sequences by length, so it differs from seq-mean-token-mean on ragged batches.
    seq_loss, _ = compute_policy_loss_gspo(
        old_log_prob, log_prob, advantages, response_mask, loss_agg_mode="token-mean", config=config
    )
    assert not torch.allclose(loss, seq_loss)


def test_gspo_tokmean_uses_global_token_count():
    old_log_prob, log_prob, advantages, response_mask = _inputs(seed=2)
    dp_size, global_tokens = 4, 100
    config = _actor_config("gspo_tokmean", {"dp_size": dp_size, "batch_num_tokens": global_tokens})

    loss, _ = compute_policy_loss_gspo_tokmean(
        old_log_prob, log_prob, advantages, response_mask, loss_agg_mode="token-mean", config=config
    )
    _, pg_losses, _ = _reference_gspo(old_log_prob, log_prob, advantages, response_mask, _actor_config("gspo"))
    expected = (pg_losses * response_mask).sum() / global_tokens * dp_size
    torch.testing.assert_close(loss, expected)
