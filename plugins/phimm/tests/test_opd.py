"""OPD teacher batch (option d), teacher log-probs on student tokens and the advantage."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from tensordict import NonTensorData, TensorDict

from recipe.phimm.agentic import opd


def _nested(rows, dtype=torch.int64):
    return torch.nested.as_nested_tensor([torch.tensor(r, dtype=dtype) for r in rows], layout=torch.jagged)


def test_teacher_scores_native_header_and_student_body():
    prompts, responses = [[1, 2, 3], [5], [4]], [[20, 21, 30, 31], [5], [40, 41]]
    header = {"opd_teacher_prefix": [7, 8, 9], "asr_format_len": 2}
    data = {
        "prompts": _nested(prompts),
        "responses": _nested(responses),
        # Sample 1 is padding (all masked, extra fields copied from a real sample); sample 2 has no header.
        "response_mask": _nested([[0, 0, 1, 1], [0], [1, 1]]),
        "position_ids": _nested([list(range(len(p) + len(r))) for p, r in zip(prompts, responses, strict=False)]),
        "multi_modal_inputs": torch.stack([NonTensorData({}) for _ in prompts]),
        "extra_fields": [header, header, {}],
        "temperature": NonTensorData(1.0),
    }
    teacher, skips = opd.build_teacher_batch(data)
    expected = [[1, 2, 3, 7, 8, 9, 30, 31], [5, 5], [4, 40, 41]]
    assert [t.tolist() for t in teacher["input_ids"].unbind()] == expected
    assert [t.tolist() for t in teacher["position_ids"].unbind()] == [list(range(len(e))) for e in expected]
    assert skips == [2, 0, 0] and teacher["temperature"] == 1.0
    # An engine whose log-prob row r is the id of token r + 1 (vLLM prompt_logprobs layout).
    log_probs = _nested([e[1:] + [0] for e in expected], dtype=torch.float32)
    out = opd.teacher_log_probs_for_student(log_probs, teacher, data, skips)
    assert [t.tolist() for t in out.unbind()] == [[0, 0, 30, 31], [5], [40, 41]]


class _Batch(SimpleNamespace):
    def __len__(self):
        return len(self.keys)


def test_advantage_is_clamped_teacher_student_log_ratio_on_body_tokens(monkeypatch):
    data = TensorDict(
        {
            "response_mask": _nested([[0, 1, 1], [1]]),
            "old_log_probs": _nested([[-1.0, -2.0, -30.0], [-0.5]], dtype=torch.float32),
            "teacher_log_probs": _nested([[0.0, -1.5, -1.0], [-1.0]], dtype=torch.float32),
        },
        batch_size=[2],
    )
    put = {}
    monkeypatch.setattr(opd.tq, "kv_batch_get", Mock(return_value=data))
    monkeypatch.setattr(opd.tq, "kv_batch_put", lambda keys, partition_id, fields: put.update(fields=fields))
    monkeypatch.setattr(opd, "KVBatchMeta", lambda **kwargs: SimpleNamespace(**kwargs))
    worker_group = Mock()
    batch = _Batch(keys=["a", "b"], tags=[{}, {}], partition_id="train", extra_info={"temperature": 0.7})
    opd.compute_advantage(worker_group, batch)
    request = worker_group.compute_teacher_log_prob.call_args.args[0]
    assert request.extra_info["temperature"] == 1.0 and batch.extra_info["temperature"] == 0.7
    advantages = [t.tolist() for t in put["fields"]["advantages"].unbind()]
    assert advantages == [[0.0, 0.5, 10.0], [-0.5]]


class _Tok:
    def decode(self, ids, **kwargs):
        return "".join(f"<{i}>" for i in ids)


def test_dump_lists_teacher_prefix_and_first_body_log_probs(monkeypatch):
    extra = {
        "opd_teacher_prefix": [7, 8],
        "asr_format_len": 1,
        "asr_previous_context": "Previous context: hi",
        "reward_extra_info": {"data_source": "earnings_sc23", "nested": [1]},
    }
    data = {
        "prompts": _nested([[1, 2], [3]]),
        "responses": _nested([[20, 30, 31], [5]]),
        "response_mask": _nested([[0, 1, 1], [0]]),
        "old_log_probs": _nested([[-1.0, -2.0, -3.0], [0.0]], dtype=torch.float32),
        "teacher_log_probs": _nested([[0.0, -0.5, -1.0], [0.0]], dtype=torch.float32),
        "advantages": _nested([[0.0, 1.5, 2.0], [0.0]], dtype=torch.float32),
        "extra_fields": [extra, extra],
    }
    written = {}
    monkeypatch.setattr(opd.tq, "kv_batch_get", Mock(return_value=data))
    monkeypatch.setattr(opd.bf, "write_bytes", lambda path, payload: written.update({path: payload}))
    batch = _Batch(keys=["a", "pad"], tags=[{}, {"is_padding": True}], partition_id="train")
    opd.dump_opd_batch(batch, _Tok(), "az://x/step_1.jsonl", first_tokens=1)
    (line,) = written["az://x/step_1.jsonl"].decode().splitlines()
    record = json.loads(line)
    assert record["data_source"] == "earnings_sc23" and "nested" not in record
    assert record["asr_previous_context"] == "Previous context: hi" and record["asr_format_len"] == 1
    assert record["student_header"] == "<20>" and record["teacher_prefix"] == "<7><8>"
    assert record["first_body_tokens"] == ["<30>"] and record["teacher_lp_first"] == [-0.5]
    assert record["old_lp_first"] == [-2.0] and record["adv_first"] == [1.5]
    assert record["body_len"] == 2 and record["last_body_token"] == "<31>" and record["adv_outside_body"] == 0


def _fused_inputs(seed=0):
    """A micro-batch as the actor update sees it, and the model's per-token log-probs (with grad)."""
    gen = torch.Generator().manual_seed(seed)
    prompt_lens, response_lens = [3, 2, 4], [5, 3, 6]
    rows = [-torch.rand(p + r, generator=gen) * 3 for p, r in zip(prompt_lens, response_lens, strict=True)]
    values = torch.cat(rows).requires_grad_(True)
    log_probs = torch.nested.nested_tensor_from_jagged(values, offsets=torch.tensor([0, 8, 13, 23]))
    masks = [[0, 0, 1, 1, 1], [1, 1, 1], [0, 1, 1, 1, 1, 0]]  # header tokens masked; a padded tail

    def response_rows(scale):
        return _nested([(-torch.rand(r, generator=gen) * scale).tolist() for r in response_lens], torch.float32)

    data = TensorDict(
        {
            "prompts": _nested([[1] * p for p in prompt_lens]),
            "responses": _nested([[2] * r for r in response_lens]),
            "response_mask": _nested(masks),
            "teacher_log_probs": response_rows(20.0),  # some log ratios hit the +-10 clamp
            "rollout_log_probs": response_rows(3.0),  # some IS weights hit the cap of 5
            "dp_size": NonTensorData(1),
            "batch_num_tokens": NonTensorData(sum(map(sum, masks))),
            "global_batch_size": NonTensorData(3),
        },
        batch_size=[3],
    )
    return values, {"log_probs": log_probs}, data


def _actor_config():
    from verl.workers.config import ActorConfig

    return ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_micro_batch_size=3,
        clip_ratio_low=0.0003,
        clip_ratio_high=0.0004,
        policy_loss={"loss_mode": "gspo"},
        loss_agg_mode="seq-mean-token-mean",
        use_kl_loss=False,
    )


def test_fused_loss_matches_the_separate_old_log_prob_path():
    """pi_old = pi_theta: the loss and gradient with old log-probs from this forward equal those of
    the unfused path (old_log_prob forward, compute_advantage, the trainer's token IS weights)."""
    from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_rejection_mask
    from verl.workers.utils.losses import ppo_loss
    from verl.workers.utils.padding import no_padding_2_padding, response_to_nested

    # Unfused: old_log_prob = this forward's values (pi_old = pi_theta), then advantage and IS weights.
    values, output, data = _fused_inputs()
    old = no_padding_2_padding(output["log_probs"], data).detach()
    padded = data.select("response_mask", "teacher_log_probs", "rollout_log_probs").to_padded_tensor()
    mask = padded["response_mask"].float()
    advantages = (padded["teacher_log_probs"] - old).clamp(-10, 10) * mask
    weights, _, _ = compute_rollout_correction_and_rejection_mask(
        old_log_prob=old,
        rollout_log_prob=padded["rollout_log_probs"],
        response_mask=mask,
        rollout_is="token",
        rollout_is_threshold=5.0,
    )
    weights = weights.batch["rollout_is_weights"]
    assert (weights == 5).any() and (advantages.abs() == 10).any()
    unfused = data.copy()
    for key, value in {"old_log_probs": old, "advantages": advantages, "rollout_is_weights": weights}.items():
        unfused[key] = response_to_nested(value, data["response_mask"])
    loss_ref, metrics_ref = ppo_loss(_actor_config(), output, unfused)
    loss_ref.backward()
    grad_ref = values.grad.clone()

    values, output, data = _fused_inputs()
    data[opd.FUSED_KEY] = NonTensorData(True)
    data[opd.IS_LEVEL_KEY] = NonTensorData("token")
    data[opd.IS_THRESHOLD_KEY] = NonTensorData(5.0)
    loss, metrics = opd.opd_ppo_loss(_actor_config(), output, data)
    loss.backward()

    torch.testing.assert_close(loss, loss_ref, rtol=0, atol=0)
    torch.testing.assert_close(values.grad, grad_ref, rtol=0, atol=0)
    assert values.grad.abs().sum() > 0
    assert metrics["actor/pg_clipfrac"].values == [0] and metrics["actor/ppo_kl"].values == [0]
    assert metrics["rollout_corr/rollout_is_max"].values == [5]


def test_fused_loss_without_the_flag_is_ppo_loss():
    from verl.workers.utils.losses import ppo_loss
    from verl.workers.utils.padding import response_to_nested

    values, output, data = _fused_inputs()
    data["old_log_probs"] = data["rollout_log_probs"]
    data["advantages"] = response_to_nested(torch.ones(3, 6), data["response_mask"])
    loss, _ = opd.opd_ppo_loss(_actor_config(), output, data)
    loss_ref, _ = ppo_loss(_actor_config(), output, data)
    torch.testing.assert_close(loss, loss_ref, rtol=0, atol=0)


def test_fused_loss_reports_the_old_log_prob_stage_metrics_without_entropy_gradient():
    from verl.trainer.ppo.rollout_corr_helper import compute_offpolicy_metrics
    from verl.workers.utils.padding import no_padding_2_padding

    values, output, data = _fused_inputs()
    entropy_values = torch.rand(values.shape[0]).requires_grad_(True)
    output["entropy"] = torch.nested.nested_tensor_from_jagged(entropy_values, offsets=output["log_probs"].offsets())
    data[opd.FUSED_KEY] = NonTensorData(True)
    data[opd.IS_LEVEL_KEY] = NonTensorData("token")
    data[opd.IS_THRESHOLD_KEY] = NonTensorData(5.0)
    loss, metrics = opd.opd_ppo_loss(_actor_config(), output, data)
    loss.backward()
    assert entropy_values.grad is None and values.grad is not None
    assert "actor/entropy_loss" in metrics

    old = no_padding_2_padding(output["log_probs"], data).detach()
    padded = data.select("response_mask", "rollout_log_probs").to_padded_tensor()
    mask = padded["response_mask"].bool()
    diff = (old.exp() - padded["rollout_log_probs"].exp()).abs()[mask]
    assert metrics["training/rollout_probs_diff_mean"].values == [pytest.approx(diff.mean().item())]
    assert metrics["training/rollout_probs_diff_max"].values == [pytest.approx(diff.max().item())]
    expected = compute_offpolicy_metrics(old, padded["rollout_log_probs"], mask.float())
    assert metrics["rollout_corr/log_ppl_diff"].values == [pytest.approx(expected["log_ppl_diff"])]
    assert "rollout_corr/rollout_is_ratio_fraction_low" in metrics


def test_replay_buffer_poll_interval_override():
    from omegaconf import OmegaConf

    from recipe.phimm.agentic.trainer import ASRTrainerMixin

    class Base:
        def _build_replay_buffer(self):
            return SimpleNamespace(poll_interval=2.0)

    class Trainer(ASRTrainerMixin, Base):
        pass

    trainer = Trainer()
    trainer.config = OmegaConf.create({"asr": {}})
    assert trainer._build_replay_buffer().poll_interval == 2.0
    trainer.config = OmegaConf.create({"asr": {"replay_buffer_poll_interval": 0.2}})
    assert trainer._build_replay_buffer().poll_interval == 0.2


def test_fused_opd_preserves_independent_log_probs_for_preflight_dump(monkeypatch):
    from omegaconf import OmegaConf

    from recipe.phimm.agentic import trainer as trainer_module

    monkeypatch.setattr(trainer_module, "opd_fused_old_log_prob", lambda config: True)
    trainer = trainer_module.ASRTrainerMixin()
    trainer.config = OmegaConf.create({"opd": {"dump_steps": 2}})
    for step, expected in [(1, False), (2, False), (3, True)]:
        trainer.global_steps = step
        assert trainer._use_fused_opd() is expected
