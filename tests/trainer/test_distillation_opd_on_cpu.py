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
"""On-policy distillation (k1) losses on CPU."""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from verl.trainer.distillation.losses import distillation_loss, distillation_ppo_loss
from verl.utils import tensordict_utils as tu
from verl.workers.config import DistillationConfig, DistillationLossConfig

PROMPT_LENS = [2, 3]
RESPONSE_LENS = [3, 2]


def _nested(rows):
    return torch.nested.as_nested_tensor([torch.as_tensor(r) for r in rows], layout=torch.jagged)


def _data(**extra):
    prompts = _nested([torch.arange(n) for n in PROMPT_LENS])
    responses = _nested([torch.arange(n) for n in RESPONSE_LENS])
    response_mask = _nested([torch.ones(n, dtype=torch.int64) for n in RESPONSE_LENS])
    data = TensorDict(
        {"prompts": prompts, "responses": responses, "response_mask": response_mask, **extra}, batch_size=[2]
    )
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=None, global_batch_size=None)
    return data


def _full_seq(values_per_row):
    """Nested (prompt + response) tensor; row r holds the value predicting token r + 1."""
    return _nested(values_per_row)


def _response_rows(full_rows):
    """The response-predicting rows: [P - 1, P + R - 1)."""
    return [row[p - 1 : p - 1 + r] for row, p, r in zip(full_rows, PROMPT_LENS, RESPONSE_LENS, strict=True)]


def _actor_config(loss_agg_mode="token-mean"):
    return SimpleNamespace(loss_agg_mode=loss_agg_mode, global_batch_info={}, loss_scale_factor=None)


def _token_mean(rows):
    flat = torch.cat(rows)
    return flat.mean()


def test_on_policy_distillation_advantage_is_negative_reverse_kl():
    """OPD (k1 + policy gradient): advantage_t = -(log p_s(y_t) - log p_t(y_t)).

    On-policy (old = current) vanilla PG gives loss = mean(-A) = mean reverse-KL estimate
    and d loss / d log p_s(y_t) = -A_t / N.
    """
    gen = torch.Generator().manual_seed(2)
    full_lens = [p + r for p, r in zip(PROMPT_LENS, RESPONSE_LENS, strict=True)]
    student = [-torch.rand(n, generator=gen) * 2 for n in full_lens]
    teacher = [-torch.rand(n, generator=gen) * 2 for n in full_lens]
    packed = _full_seq(student)
    student_values = packed.values().clone().requires_grad_(True)
    offsets = packed.offsets()
    student_nested = torch.nested.nested_tensor_from_jagged(student_values, offsets=offsets)

    data = _data(
        teacher_logprobs=_full_seq([t.unsqueeze(-1) for t in teacher]),
        old_log_probs=_nested(_response_rows(student)),
    )
    config = DistillationConfig(
        enabled=False,
        distillation_loss=DistillationLossConfig(
            loss_mode="k1",
            use_task_rewards=False,
            use_policy_gradient=True,
            loss_max_clamp=None,
        ),
    )
    loss, _ = distillation_loss(_actor_config(), config, {"log_probs": student_nested}, data)

    reverse_kl = [s - t for s, t in zip(_response_rows(student), _response_rows(teacher), strict=True)]
    torch.testing.assert_close(loss, _token_mean(reverse_kl))
    loss.backward()
    num_tokens = sum(RESPONSE_LENS)
    grads = student_values.grad
    for row, p, r, rk in zip(range(2), PROMPT_LENS, RESPONSE_LENS, reverse_kl, strict=True):
        start = offsets[row].item() + p - 1
        torch.testing.assert_close(grads[start : start + r], rk / num_tokens)


def _gspo_actor_config(kl_coef=0.001):
    from verl.workers.config import FSDPActorConfig

    return FSDPActorConfig(
        strategy="fsdp2",
        ppo_mini_batch_size=4,
        ppo_micro_batch_size_per_gpu=1,
        rollout_n=1,
        use_kl_loss=kl_coef > 0,
        kl_loss_coef=kl_coef,
        kl_loss_type="low_var_kl",
        clip_ratio_low=0.0003,
        clip_ratio_high=0.0004,
        loss_agg_mode="seq-mean-token-mean",
        policy_loss={"loss_mode": "gspo"},
        entropy_coeff=0.0,
    )


def _opd_actor_inputs(mask_rows=None, seed=3):
    gen = torch.Generator().manual_seed(seed)
    full_lens = [p + r for p, r in zip(PROMPT_LENS, RESPONSE_LENS, strict=True)]
    student = [-torch.rand(n, generator=gen) * 2 for n in full_lens]
    teacher = [-torch.rand(n, generator=gen) * 2 for n in full_lens]
    old = [s - 0.02 for s in _response_rows(student)]
    ref = [s - 0.3 for s in _response_rows(student)]
    data = _data(
        teacher_logprobs=_full_seq([t.unsqueeze(-1) for t in teacher]),
        old_log_probs=_nested(old),
        ref_log_prob=_nested(ref),
    )
    if mask_rows is not None:
        data["response_mask"] = _nested([torch.as_tensor(m, dtype=torch.int64) for m in mask_rows])
        # Training always passes the global batch size/token count; this micro-batch is fully masked,
        # the rest of the global batch is not.
        tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=8, global_batch_size=4)
    packed = _full_seq(student)
    values = packed.values().clone().requires_grad_(True)
    output = {"log_probs": torch.nested.nested_tensor_from_jagged(values, offsets=packed.offsets())}
    return data, output, values, student, teacher


def _opd_actor_config(**kwargs):
    return DistillationConfig(
        enabled=False,
        distillation_loss=DistillationLossConfig(
            loss_mode="k1",
            use_task_rewards=False,
            use_policy_gradient=True,
            policy_loss_from_actor=True,
            loss_max_clamp=10.0,
            **kwargs,
        ),
    )


def test_opd_policy_loss_from_actor_matches_task_reward_loss_with_k1_advantage():
    """With policy_loss_from_actor, OPD == the actor's own ppo_loss (GSPO, clip, KL) with A = -k1."""
    from verl.workers.utils.losses import ppo_loss

    data, output, _, student, teacher = _opd_actor_inputs()
    actor = _gspo_actor_config()
    loss, metrics = distillation_ppo_loss(actor, _opd_actor_config(), output, data)

    advantages = [-(s - t) for s, t in zip(_response_rows(student), _response_rows(teacher), strict=True)]
    ref_data, ref_output, _, _, _ = _opd_actor_inputs()
    ref_data["advantages"] = _nested(advantages)
    expected, expected_metrics = ppo_loss(_gspo_actor_config(), ref_output, ref_data)
    torch.testing.assert_close(loss, expected)
    assert "kl_loss" in metrics and "distillation/loss" in metrics


def test_opd_policy_loss_from_actor_keeps_reference_kl():
    losses = []
    for coef in (0.0, 0.001, 1.0):
        data, output, _, _, _ = _opd_actor_inputs()
        loss, _ = distillation_ppo_loss(_gspo_actor_config(kl_coef=coef), _opd_actor_config(), output, data)
        losses.append(loss.item())
    assert losses[0] != losses[1] != losses[2]


def test_opd_fully_masked_micro_batch_is_finite():
    data, output, values, _, _ = _opd_actor_inputs(mask_rows=[[0, 0, 0], [0, 0]])
    loss, metrics = distillation_ppo_loss(_gspo_actor_config(), _opd_actor_config(), output, data)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(values.grad).all() and not values.grad.any()
    assert metrics["distillation/loss_min"].values[0] == float("inf")


def test_opd_legacy_path_fully_masked_micro_batch_does_not_crash():
    data, output, _, _, _ = _opd_actor_inputs(mask_rows=[[0, 0, 0], [0, 0]])
    config = DistillationConfig(
        enabled=False,
        distillation_loss=DistillationLossConfig(
            loss_mode="k1", use_task_rewards=False, use_policy_gradient=True, loss_max_clamp=10.0
        ),
    )
    loss, _ = distillation_loss(_actor_config("seq-mean-token-mean"), config, output, data)
    assert torch.isfinite(loss)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"use_policy_gradient": False, "loss_mode": "k3"},
        {"use_task_rewards": True},
    ],
)
def test_policy_loss_from_actor_validation(kwargs):
    base = {"loss_mode": "k1", "use_task_rewards": False, "use_policy_gradient": True, "policy_loss_from_actor": True}
    with pytest.raises(ValueError, match="policy_loss_from_actor"):
        DistillationLossConfig(**{**base, **kwargs})


def test_loss_range_metrics_aggregate_across_ranks_with_empty_micro_batches():
    """Ranks with different numbers of fully masked micro-batches still aggregate min/max."""
    from verl.trainer.distillation.losses import compute_distillation_loss_range
    from verl.utils.metric import Metric
    from verl.utils.py_functional import append_to_dict

    def rank_metrics(micro_batches):
        metrics = {}
        for losses, mask in micro_batches:
            append_to_dict(
                metrics,
                compute_distillation_loss_range(torch.tensor([losses]), torch.tensor([mask], dtype=torch.bool)),
            )
        return metrics

    rank0 = rank_metrics([([5.0, 9.0], [False, False]), ([2.0, 3.0], [True, True])])
    rank1 = rank_metrics([([1.5, 4.0], [True, True]), ([0.5, 7.0], [False, True])])
    lo = Metric.aggregate_dp([rank0["distillation/loss_min"], rank1["distillation/loss_min"]])
    hi = Metric.aggregate_dp([rank0["distillation/loss_max"], rank1["distillation/loss_max"]])
    assert float(lo) == 1.5 and float(hi) == 7.0


def test_opd_ignores_trainer_advantages_from_task_rewards():
    """The trainer still writes data["advantages"] (e.g. GRPO group-normalized task rewards);
    with policy_loss_from_actor the actor uses only A_t = -clamp(log p_s - log p_t)."""
    data, output, values, student, teacher = _opd_actor_inputs()
    loss_clean, _ = distillation_ppo_loss(_gspo_actor_config(), _opd_actor_config(), output, data)
    grad_clean = torch.autograd.grad(loss_clean, values)[0]

    data2, output2, values2, _, _ = _opd_actor_inputs()
    data2["advantages"] = _nested([torch.full((r,), 123.0) for r in RESPONSE_LENS])  # e.g. GRPO-normalized
    loss_noisy, _ = distillation_ppo_loss(_gspo_actor_config(), _opd_actor_config(), output2, data2)
    grad_noisy = torch.autograd.grad(loss_noisy, values2)[0]
    torch.testing.assert_close(loss_noisy, loss_clean)
    torch.testing.assert_close(grad_noisy, grad_clean)
