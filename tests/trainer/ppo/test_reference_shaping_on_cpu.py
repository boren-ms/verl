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

"""CPU coverage for LUFFY policy shaping of reference rows mixed with on-policy GSPO rows."""

import pytest
import torch

from verl.trainer.ppo.core_algos import compute_policy_loss_with_reference_shaping, get_policy_loss_fn
from verl.workers.config.actor import ActorConfig, PolicyLossConfig

GAMMA = 0.1
GLOBAL_BATCH = 8
MODE = "seq-mean-token-mean"


def _config() -> ActorConfig:
    config = ActorConfig(
        strategy="fsdp",
        rollout_n=8,
        ppo_micro_batch_size_per_gpu=1,
        clip_ratio=0.2,
        clip_ratio_low=0.0003,
        clip_ratio_high=0.0004,
        loss_agg_mode="seq-mean-token-mean",
        policy_loss=PolicyLossConfig(loss_mode="gspo", off_policy_shaping_gamma=GAMMA),
    )
    # The engine always passes the configured global mini-batch, independent of how many rows are references.
    config.global_batch_info.update(dp_size=1, batch_num_tokens=None, global_batch_size=GLOBAL_BATCH)
    return config


def _batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    rows, length = 5, 6
    old_log_prob = -torch.rand(rows, length, generator=g) * 2
    log_prob = (old_log_prob + 0.01 * torch.randn(rows, length, generator=g)).requires_grad_(True)
    advantages = torch.randn(rows, 1, generator=g).expand(rows, length).clone()
    response_mask = torch.ones(rows, length)
    response_mask[1, 4:] = 0
    response_mask[3, 2:] = 0
    weights = 0.5 + torch.rand(rows, length, generator=g)
    reference = torch.tensor([0, 0, 1, 0, 1])
    return old_log_prob, log_prob, advantages, response_mask, weights, reference


def _grad(loss, log_prob):
    (grad,) = torch.autograd.grad(loss, log_prob)
    return grad


def test_on_policy_gradients_equal_the_unshaped_loss_bitwise():
    old_log_prob, log_prob, advantages, response_mask, weights, reference = _batch()
    config = _config()
    gspo = get_policy_loss_fn("gspo")
    on_policy = reference == 0

    mixed, metrics = compute_policy_loss_with_reference_shaping(
        gspo, old_log_prob, log_prob, advantages, response_mask, reference, GAMMA, MODE, config, weights
    )
    # Switch off: the same on-policy rows trained alone with the unchanged GSPO loss.
    plain, plain_metrics = gspo(
        old_log_prob[on_policy],
        log_prob[on_policy],
        advantages[on_policy],
        response_mask[on_policy],
        "seq-mean-token-mean",
        config,
        weights[on_policy],
    )
    mixed_grad, plain_grad = _grad(mixed, log_prob), _grad(plain, log_prob)
    assert torch.equal(mixed_grad[on_policy], plain_grad[on_policy])
    # Clip fraction and ppo_kl cover on-policy rows only.
    assert metrics.keys() == plain_metrics.keys()
    for key, value in metrics.items():
        assert value == pytest.approx(plain_metrics[key], abs=1e-7)


def test_reference_rows_use_shaped_probability_without_ratio_clip_or_weights():
    old_log_prob, log_prob, advantages, response_mask, weights, reference = _batch(seed=1)
    config = _config()
    gspo = get_policy_loss_fn("gspo")
    mixed, _ = compute_policy_loss_with_reference_shaping(
        gspo, old_log_prob, log_prob, advantages, response_mask, reference, GAMMA, MODE, config, weights
    )
    grad = _grad(mixed, log_prob)
    p = log_prob.detach().exp()
    lengths = response_mask.sum(-1, keepdim=True)
    # d/dlogp of -A * p/(p+gamma), token-mean within the row, one sequence of the global batch.
    expected = -advantages * p * GAMMA / (p + GAMMA) ** 2 * response_mask / (lengths + 1e-8) / GLOBAL_BATCH
    rows = reference == 1
    torch.testing.assert_close(grad[rows], expected[rows])
    # Far from the old policy the GSPO clip would zero an on-policy gradient; shaping is not clipped.
    shifted = (old_log_prob + 1.0).requires_grad_(True)
    loss, _ = compute_policy_loss_with_reference_shaping(
        gspo, old_log_prob, shifted, advantages, response_mask, reference, GAMMA, "seq-mean-token-mean", config
    )
    grad = _grad(loss, shifted)
    assert (grad[rows][response_mask[rows].bool()] != 0).all()


def test_reference_loss_value_and_gamma_validation():
    old_log_prob, log_prob, advantages, response_mask, _, _ = _batch(seed=2)
    config = _config()
    gspo = get_policy_loss_fn("gspo")
    reference = torch.ones(5, dtype=torch.long)
    loss, _ = compute_policy_loss_with_reference_shaping(
        gspo, old_log_prob, log_prob, advantages, response_mask, reference, GAMMA, "seq-mean-token-mean", config
    )
    p = log_prob.detach().exp()
    per_row = ((-advantages * p / (p + GAMMA)) * response_mask).sum(-1) / (response_mask.sum(-1) + 1e-8)
    torch.testing.assert_close(loss.detach(), per_row.sum() / GLOBAL_BATCH)
    for gamma in (None, 0.0):
        with pytest.raises(ValueError, match="off_policy_shaping_gamma"):
            compute_policy_loss_with_reference_shaping(
                gspo, old_log_prob, log_prob, advantages, response_mask, reference, gamma, "seq-mean-token-mean", config
            )
