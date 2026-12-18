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
"""Offline KD (top-k forward KL + CE) and on-policy distillation advantage on CPU."""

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


def _kd_config(kd_coef, ce_coef):
    return DistillationConfig(
        enabled=False,
        distillation_loss=DistillationLossConfig(
            loss_mode="forward_kl_topk",
            topk=4,
            use_task_rewards=False,
            use_policy_gradient=False,
            distillation_loss_coef=kd_coef,
            ce_loss_coef=ce_coef,
            loss_max_clamp=None,
        ),
    )


def _kd_model_output(seed=0):
    gen = torch.Generator().manual_seed(seed)
    full_lens = [p + r for p, r in zip(PROMPT_LENS, RESPONSE_LENS, strict=True)]
    kl = [torch.rand(n, generator=gen) for n in full_lens]
    log_probs = [-torch.rand(n, generator=gen) * 3 for n in full_lens]
    mass = [torch.full((n,), 0.9) for n in full_lens]
    output = {
        "distillation_losses": _full_seq(kl),
        "student_mass": _full_seq(mass),
        "teacher_mass": _full_seq(mass),
        "log_probs": _full_seq(log_probs),
    }
    return output, kl, log_probs


def _token_mean(rows):
    flat = torch.cat(rows)
    return flat.mean()


@pytest.mark.parametrize("kd_coef,ce_coef", [(0.8, 1.0), (0.0, 1.0), (1.0, 0.5)])
def test_offline_kd_loss_combines_topk_kl_and_ce(kd_coef, ce_coef):
    model_output, kl, log_probs = _kd_model_output()
    loss, metrics = distillation_ppo_loss(
        config=_actor_config(),
        distillation_config=_kd_config(kd_coef, ce_coef),
        model_output=model_output,
        data=_data(),
    )
    expected_kl = _token_mean(_response_rows(kl))
    expected_ce = _token_mean([-row for row in _response_rows(log_probs)])
    torch.testing.assert_close(loss, kd_coef * expected_kl + ce_coef * expected_ce)
    torch.testing.assert_close(float(metrics["distillation/loss"].aggregate()), expected_kl.item())
    torch.testing.assert_close(float(metrics["distillation/ce_loss"].aggregate()), expected_ce.item())


def test_pure_topk_distillation_is_unchanged_without_ce():
    """ce_loss_coef=0 keeps the original contract: KD-only loss with coefficient 1."""
    model_output, kl, _ = _kd_model_output(seed=1)
    model_output.pop("log_probs")  # distillation-only runs do not compute student log-probs
    config = _kd_config(kd_coef=0.3, ce_coef=0.0)
    loss, metrics = distillation_ppo_loss(
        config=_actor_config(), distillation_config=config, model_output=model_output, data=_data()
    )
    torch.testing.assert_close(loss, _token_mean(_response_rows(kl)))
    assert "distillation/ce_loss" not in metrics
    assert config.distillation_loss.skips_policy_log_probs


def test_ce_requires_student_log_probs():
    assert not _kd_config(kd_coef=0.8, ce_coef=1.0).distillation_loss.skips_policy_log_probs


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(ce_loss_coef=-1.0, use_task_rewards=False, use_policy_gradient=False),
        dict(ce_loss_coef=1.0, use_task_rewards=True, use_policy_gradient=False),
        dict(ce_loss_coef=1.0, use_task_rewards=False, use_policy_gradient=True),
    ],
)
def test_ce_loss_config_validation(kwargs):
    with pytest.raises(ValueError):
        DistillationLossConfig(loss_mode="forward_kl_topk", topk=4, **kwargs)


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


@pytest.mark.parametrize("strategy", ["fsdp2", "veomni"])
def test_topk_logits_processor_supports_fsdp2(strategy):
    """FSDP2 and VeOmni run the same remove-padding top-k loss as FSDP."""
    from verl.trainer.distillation.losses import compute_topk_loss

    gen = torch.Generator().manual_seed(0)
    vocab, topk, lens = 11, 4, [3, 5]
    student_logits = torch.randn(1, sum(lens), vocab, generator=gen)
    teacher_ids = _nested([torch.stack([torch.randperm(vocab, generator=gen)[:topk] for _ in range(n)]) for n in lens])
    teacher_logprobs = _nested([torch.log_softmax(torch.randn(n, topk, generator=gen), dim=-1) for n in lens])
    data = TensorDict({"teacher_ids": teacher_ids, "teacher_logprobs": teacher_logprobs}, batch_size=[2])
    config = _kd_config(0.8, 1.0)

    expected = compute_topk_loss(SimpleNamespace(strategy="fsdp"), config, data, student_logits, "thd")
    actual = compute_topk_loss(SimpleNamespace(strategy=strategy), config, data, student_logits, "thd")

    assert actual.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key])
    assert expected["distillation_losses"].shape == (1, sum(lens))


def _topk_inputs(seed=0, vocab=11, topk=4, lens=(3, 5)):
    gen = torch.Generator().manual_seed(seed)
    student_logits = torch.randn(1, sum(lens), vocab, generator=gen) * 3
    teacher_full = torch.log_softmax(torch.randn(sum(lens), vocab, generator=gen) * 3, dim=-1)
    top = torch.topk(teacher_full, k=topk, dim=-1)
    split = lambda x: _nested(list(torch.split(x, list(lens))))  # noqa: E731
    data = TensorDict({"teacher_ids": split(top.indices), "teacher_logprobs": split(top.values)}, batch_size=[2])
    return student_logits, top.indices, top.values, data


def _topk_config(temperature, clamp=None):
    return DistillationConfig(
        enabled=False,
        distillation_loss=DistillationLossConfig(
            loss_mode="forward_kl_topk",
            topk=4,
            use_task_rewards=False,
            use_policy_gradient=False,
            distillation_loss_coef=0.8,
            ce_loss_coef=1.0,
            loss_max_clamp=None,
            log_prob_min_clamp=clamp,
            kd_temperature=temperature,
        ),
    )


@pytest.mark.parametrize("temperature", [1.0, 2.0])
def test_topk_kd_temperature_matches_reference(temperature):
    """T^2 * KL(renormalized teacher top-k at T || student at T), student over the full vocabulary."""
    from verl.trainer.distillation.losses import compute_topk_loss

    student_logits, ids, teacher_lp, data = _topk_inputs()
    student_logits.requires_grad_(True)
    out = compute_topk_loss(SimpleNamespace(strategy="fsdp2"), _topk_config(temperature), data, student_logits, "thd")

    logits = student_logits.detach().clone().requires_grad_(True)
    student_t = torch.log_softmax(logits[0] / temperature, dim=-1).gather(-1, ids)
    teacher_t = torch.log_softmax(teacher_lp / temperature, dim=-1) if temperature != 1.0 else teacher_lp
    expected = temperature**2 * (teacher_t.exp() * (teacher_t - student_t)).sum(-1)
    torch.testing.assert_close(out["distillation_losses"][0], expected)

    out["distillation_losses"].sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(student_logits.grad, logits.grad)
    # Diagnostics stay at T=1.
    torch.testing.assert_close(
        out["student_mass"][0], torch.log_softmax(logits[0].detach(), -1).gather(-1, ids).exp().sum(-1)
    )


def test_topk_kd_temperature_one_is_unchanged_with_clamp():
    from verl.trainer.distillation.losses import compute_topk_loss

    student_logits, ids, teacher_lp, data = _topk_inputs(seed=3)
    out = compute_topk_loss(SimpleNamespace(strategy="fsdp"), _topk_config(1.0, -2.0), data, student_logits, "thd")
    student = torch.log_softmax(student_logits[0], -1).gather(-1, ids).clamp_min(-2.0)
    teacher = teacher_lp.clamp_min(-2.0)
    torch.testing.assert_close(out["distillation_losses"][0], (teacher.exp() * (teacher - student)).sum(-1))


def test_kd_temperature_validation():
    with pytest.raises(ValueError, match="positive"):
        DistillationLossConfig(loss_mode="forward_kl_topk", topk=4, kd_temperature=0.0)
    with pytest.raises(ValueError, match="forward_kl_topk"):
        DistillationLossConfig(loss_mode="k1", use_policy_gradient=True, kd_temperature=2.0)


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
