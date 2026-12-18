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

"""Reference rows (luffy_reference) train with the same policy loss as sampled rows; the field only adds metrics."""

import pytest
import torch
from tensordict import TensorDict

from verl.trainer.ppo.core_algos import get_policy_loss_fn
from verl.utils import tensordict_utils as tu
from verl.workers.config.actor import ActorConfig, PolicyLossConfig
from verl.workers.utils import losses

ROWS, LENGTH, GLOBAL_BATCH = 6, 5, 6
REFERENCE = torch.tensor([0, 0, 1, 0, 1, 0])


def _config(use_kl_loss=True):
    return ActorConfig(
        strategy="fsdp",
        rollout_n=8,
        ppo_micro_batch_size_per_gpu=1,
        clip_ratio=0.2,
        clip_ratio_low=0.2,
        clip_ratio_high=0.28,
        loss_agg_mode="seq-mean-token-mean",
        use_kl_loss=use_kl_loss,
        kl_loss_coef=0.001,
        kl_loss_type="low_var_kl",
        policy_loss=PolicyLossConfig(loss_mode="gspo"),
    )


def _inputs(seed=0, *, same_policy=False, reference=True):
    g = torch.Generator().manual_seed(seed)
    old_log_prob = -torch.rand(ROWS, LENGTH, generator=g) * 2
    noise = 0.0 if same_policy else 0.05 * torch.randn(ROWS, LENGTH, generator=g)
    log_prob = (old_log_prob + noise).clone().requires_grad_(True)
    advantages = torch.randn(ROWS, 1, generator=g).expand(ROWS, LENGTH).clone()
    advantages[REFERENCE.bool()] = torch.tensor([0.5, 0.2]).unsqueeze(-1)  # capped, non-negative
    response_mask = torch.ones(ROWS, LENGTH, dtype=torch.int64)
    response_mask[1, 3:] = 0
    response_mask[2, 2:] = 0  # a 2-token reference row
    fields = {
        "response_mask": response_mask,
        "old_log_probs": old_log_prob,
        "advantages": advantages,
        "rollout_is_weights": torch.ones(ROWS, LENGTH) if same_policy else 0.5 + torch.rand(ROWS, LENGTH, generator=g),
        "ref_log_prob": old_log_prob - 0.1,
    }
    if reference:
        fields["luffy_reference"] = REFERENCE.clone()
    data = TensorDict(fields, batch_size=[ROWS])
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=None, global_batch_size=GLOBAL_BATCH)
    return data, log_prob


@pytest.fixture(autouse=True)
def _padded_model_output(monkeypatch):
    # The test feeds padded [rows, length] log-probs directly; unpadding is covered elsewhere.
    monkeypatch.setattr(losses, "no_padding_2_padding", lambda tensor, data: tensor)


def _loss(config, data, log_prob):
    loss, metrics = losses.ppo_loss(config, {"log_probs": log_prob}, data)
    (grad,) = torch.autograd.grad(loss, log_prob)
    return loss, grad, metrics


def test_reference_field_changes_neither_loss_nor_gradient_bitwise():
    # Without the field the code path is the unchanged dev ppo_loss; with it, only metrics are added.
    plain, plain_log_prob = _inputs(reference=False)
    marked, marked_log_prob = _inputs(reference=True)
    loss, grad, metrics = _loss(_config(), plain, plain_log_prob)
    marked_loss, marked_grad, marked_metrics = _loss(_config(), marked, marked_log_prob)
    assert torch.equal(loss, marked_loss) and torch.equal(grad, marked_grad)
    assert not any(key.startswith("luffy/") for key in metrics)
    # The field adds only monitoring keys: luffy/* and ref_clipfrac (logged as actor/ref_clipfrac).
    assert {key for key in marked_metrics if not key.startswith("luffy/") and key != "ref_clipfrac"} == set(metrics)
    assert "ref_clipfrac" not in metrics

    # The unchanged path is exactly GSPO over all rows plus the KL term.
    config = _config()
    config.global_batch_info.update(dp_size=1, batch_num_tokens=None, global_batch_size=GLOBAL_BATCH)
    pg_loss, _ = get_policy_loss_fn("gspo")(
        old_log_prob=plain["old_log_probs"],
        log_prob=plain_log_prob,
        advantages=plain["advantages"],
        response_mask=plain["response_mask"].bool(),
        loss_agg_mode="seq-mean-token-mean",
        config=config,
        rollout_is_weights=plain["rollout_is_weights"],
    )
    assert metrics["actor/pg_loss"].aggregate() == pg_loss.item()


def test_reference_row_gradient_is_length_normalized_sft_scaled_by_advantage():
    # One update per step: old log-probs are the current policy (s = 1) and the rollout IS weight is 1.
    data, log_prob = _inputs(same_policy=True)
    _, grad, _ = _loss(_config(use_kl_loss=False), data, log_prob)
    mask = data["response_mask"].bool()
    for row in REFERENCE.nonzero().flatten().tolist():
        tokens = int(mask[row].sum())
        advantage = float(data["advantages"][row, 0])
        # d/d log pi(y_t) of -A * s, s = exp(mean_t log pi - sg) -> -A / |y| per token, averaged over the global batch.
        expected = torch.where(mask[row], torch.tensor(-advantage / tokens / GLOBAL_BATCH), torch.tensor(0.0))
        torch.testing.assert_close(grad[row], expected, rtol=1e-6, atol=1e-9)


def test_reference_metrics_split_the_policy_loss():
    data, log_prob = _inputs()
    _, _, metrics = _loss(_config(), data, log_prob)
    total = metrics["actor/pg_loss"].aggregate()
    parts = metrics["luffy/ref_pg_loss"].aggregate() + metrics["luffy/onpolicy_pg_loss"].aggregate()
    assert parts == pytest.approx(total, rel=1e-6)
    mask = data["response_mask"].bool()
    reference_rows = REFERENCE.bool()
    advantages = data["advantages"][:, 0].abs()
    assert metrics["luffy/ref_abs_adv_mass"].aggregate() == pytest.approx(
        float(advantages[reference_rows].sum()) / GLOBAL_BATCH
    )
    assert metrics["luffy/onpolicy_abs_adv_mass"].aggregate() == pytest.approx(
        float(advantages[~reference_rows].sum()) / GLOBAL_BATCH
    )
    assert metrics["luffy/ref_tokens"].aggregate() == float(mask[reference_rows].sum())
    assert 0.0 <= metrics["ref_clipfrac"].aggregate() <= 1.0
    assert "luffy/ref_clipfrac" not in metrics and "luffy/onpolicy_clipfrac" in metrics
    assert metrics["luffy/ref_clipped_tokens"].aggregate() <= metrics["luffy/ref_tokens"].aggregate()
