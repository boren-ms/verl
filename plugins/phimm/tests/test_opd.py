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
    """Shared log-probs: bitwise loss algebra and input-logprob gradients, not model forwards."""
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
    diagnostics = []
    loss, metrics = opd.opd_ppo_loss(_actor_config(), output, data, diagnostics=diagnostics)
    batch_metrics = opd.fused_batch_metrics(diagnostics)
    loss.backward()

    torch.testing.assert_close(loss, loss_ref, rtol=0, atol=0)
    torch.testing.assert_close(values.grad, grad_ref, rtol=0, atol=0)
    assert values.grad.abs().sum() > 0
    assert metrics["actor/pg_clipfrac"].values == [0] and metrics["actor/ppo_kl"].values == [0]
    assert batch_metrics["rollout_corr/rollout_is_max"] == 5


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
    diagnostics = []
    loss, metrics = opd.opd_ppo_loss(_actor_config(), output, data, diagnostics=diagnostics)
    batch_metrics = opd.fused_batch_metrics(diagnostics)
    loss.backward()
    assert entropy_values.grad is None and values.grad is not None
    assert "actor/entropy_loss" in metrics

    old = no_padding_2_padding(output["log_probs"], data).detach()
    padded = data.select("response_mask", "rollout_log_probs").to_padded_tensor()
    mask = padded["response_mask"].bool()
    diff = (old.exp() - padded["rollout_log_probs"].exp()).abs()[mask]
    assert batch_metrics["training/rollout_probs_diff_mean"] == pytest.approx(diff.mean().item())
    assert batch_metrics["training/rollout_probs_diff_max"] == pytest.approx(diff.max().item())
    expected = compute_offpolicy_metrics(old, padded["rollout_log_probs"], mask.float())
    assert batch_metrics["rollout_corr/log_ppl_diff"] == pytest.approx(expected["log_ppl_diff"])
    assert "rollout_corr/rollout_is_ratio_fraction_low" in batch_metrics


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


@pytest.mark.parametrize("threshold, expected", [("missing", 2.0), (None, None), (5, 5)])
def test_fused_threshold_default_preserves_explicit_null(monkeypatch, threshold, expected):
    _, _, data = _fused_inputs()
    monkeypatch.setattr(opd.tq, "kv_batch_get", Mock(return_value=data))
    monkeypatch.setattr(opd.tq, "kv_batch_put", Mock())
    monkeypatch.setattr(opd, "KVBatchMeta", lambda **kwargs: SimpleNamespace(**kwargs))
    batch = _Batch(keys=["a", "b", "c"], tags=[{}, {}, {}], partition_id="train", extra_info={})
    correction = {"rollout_is": "token"}
    if threshold != "missing":
        correction["rollout_is_threshold"] = threshold
    opd.compute_advantage(Mock(), batch, correction)
    assert batch.extra_info[opd.IS_THRESHOLD_KEY] == expected
    weights = opd.fused_advantage_and_is_weights(
        torch.zeros(1, 2),
        torch.ones(1, 2),
        torch.full((1, 2), -4.0),
        torch.ones(1, 2),
        "token",
        batch.extra_info[opd.IS_THRESHOLD_KEY],
    )[1]
    if expected is None:
        assert weights is None
    else:
        torch.testing.assert_close(weights, torch.full((1, 2), float(expected)))


def _diagnostic_chunks():
    from verl.workers.utils.padding import no_padding_2_padding

    _, output, data = _fused_inputs()
    old = no_padding_2_padding(output["log_probs"], data).detach()
    padded = data.select("response_mask", "rollout_log_probs").to_padded_tensor()
    # Unequal micro-batches, token counts, padding-only row, and widths.
    empty = (old[:1], padded["rollout_log_probs"][:1], torch.zeros_like(padded["response_mask"][:1]), "token", 5.0)
    first = (old[:1, :5], padded["rollout_log_probs"][:1, :5], padded["response_mask"][:1, :5], "token", 5.0)
    rest = (old[1:], padded["rollout_log_probs"][1:], padded["response_mask"][1:], "token", 5.0)
    whole = (
        torch.cat([old[:1], old]),
        torch.cat([padded["rollout_log_probs"][:1], padded["rollout_log_probs"]]),
        torch.cat([empty[2], padded["response_mask"]]),
        "token",
        5.0,
    )
    return [empty, first, rest], whole


def test_batch_diagnostics_match_whole_batch_with_unequal_micro_batches():
    chunks, whole = _diagnostic_chunks()
    expected = opd.fused_batch_metrics([whole])
    actual = opd.fused_batch_metrics(chunks)
    assert actual.keys() == expected.keys()
    for key in expected:
        assert actual[key] == pytest.approx(expected[key], rel=1e-6, abs=1e-7), key
    from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_weights

    _, is_metrics = compute_rollout_correction_weights(whole[0] - whole[1], whole[2].float(), "token", 5.0)
    for key, value in is_metrics.items():
        assert actual[f"rollout_corr/{key}"] == pytest.approx(value), key
    assert actual["rollout_corr/rollout_is_min"] == is_metrics["rollout_is_min"]


def _distributed_diagnostics_worker(rank, path):
    torch.set_num_threads(1)
    torch.distributed.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=2)
    try:
        chunks, whole = _diagnostic_chunks()
        actual = opd.fused_batch_metrics(chunks[:2] if rank == 0 else chunks[2:], torch.distributed.group.WORLD)
        expected = opd.fused_batch_metrics([whole])
        for key in expected:
            assert actual[key] == pytest.approx(expected[key], rel=1e-6, abs=1e-7), key
    finally:
        torch.distributed.destroy_process_group()


def test_batch_diagnostics_across_two_cpu_dp_ranks(tmp_path):
    torch.multiprocessing.spawn(_distributed_diagnostics_worker, args=(str(tmp_path / "gloo"),), nprocs=2, join=True)


def _audited_audio_model(monkeypatch, lora_dropout=None):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "qwen35_audio" / "src"))
    from hf_qwen35_audio import Qwen3_5AudioConfig, flash_encoder
    from hf_qwen35_audio.audio_embedding import AudioEmbedding

    # Exercise the actual encoder's CPU SDPA path even when flash_attn is installed.
    monkeypatch.setattr(flash_encoder, "_flash_attn_available", False)
    config = Qwen3_5AudioConfig(
        vocab_size=64,
        hidden_size=8,
        embd_layer={"embedding_cls": "audio", "projection_cls": "mlp"},
        audio_processor={
            "name": "flash",
            "config": {
                "input_size": 8,
                "hidden_size": 8,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "intermediate_size": 16,
                "num_hidden_layers": 1,
                "frontend_window_size": 8,
                "frontend_layers": [{"out_dim": 2, "kernel_size": [3, 3], "stride": [1, 1], "padding": [1, 1]}],
                "causal": False,
                "sliding_window": 500,
                "use_local_conv": True,
                "local_conv_kernel_size": 3,
                "local_conv_use_glu": True,
                "local_conv_dropout": 0.0,
                "use_fused_kernels": False,
            },
        },
    )
    module = AudioEmbedding(
        config, **{key: value for key, value in config.embd_layer.items() if key != "embedding_cls"}
    )
    if lora_dropout is not None:
        from peft import LoraConfig, get_peft_model

        module = get_peft_model(
            module, LoraConfig(r=2, lora_alpha=2, target_modules=["audio_projection.0"], lora_dropout=lora_dropout)
        )
    return module, config


@pytest.mark.parametrize("kind", ["attention", "embedding", "lora", "batchnorm", "unknown"])
def test_loaded_model_rejects_train_eval_differences(monkeypatch, kind):
    module, config = _audited_audio_model(monkeypatch, lora_dropout=0.0)
    opd.validate_fused_model(module, config)
    if kind == "attention":
        config.attention_dropout = 0.1
    elif kind == "embedding":
        module.add_module("extra_dropout", torch.nn.Dropout(0.1))
    elif kind == "lora":
        module, config = _audited_audio_model(monkeypatch, lora_dropout=0.1)
    elif kind == "batchnorm":
        module.add_module("bn", torch.nn.BatchNorm1d(3))
    else:
        config.model_type = "unknown"
    with pytest.raises(ValueError, match="opd.fused_old_log_prob requires"):
        opd.validate_fused_model(module, config)


@pytest.mark.parametrize("backend", ["cascades", "whisper", "unknown"])
def test_unaudited_audio_backend_fails_closed_even_with_zero_dropout(monkeypatch, backend):
    module, config = _audited_audio_model(monkeypatch)
    config.audio_processor["name"] = backend
    with pytest.raises(ValueError, match="audited flash/lightpatch"):
        opd.validate_fused_model(module, config)


def test_flash_audio_with_real_hf_config_peft_and_module_hooks_matches_eval_train(monkeypatch):
    module, config = _audited_audio_model(monkeypatch, lora_dropout=0.0)
    handle = module.register_forward_hook(lambda module, args, output: None)
    opd.validate_fused_model(module, config)
    from hf_qwen35_audio.processing_qwen3_5_audio import AUDIO_PAD_TOKEN_ID

    torch.manual_seed(7)
    inputs = {
        "input_ids": torch.tensor([[AUDIO_PAD_TOKEN_ID] * 3 + [2]]),
        "input_embeds": torch.randn(1, 24, 8),
        "audio_attention_mask": torch.ones(1, 24, dtype=torch.long),
        "audio_embed_sizes": torch.tensor([3]),
        "wte": torch.nn.Embedding(64, 8),
    }
    module.eval()
    with torch.no_grad():
        expected, _ = module(**inputs)
    module.train()
    actual, _ = module(**inputs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.square().sum().backward()
    assert any(p.grad is not None for p in module.parameters() if p.requires_grad)
    handle.remove()


def test_independent_eval_train_model_forwards_and_accumulated_parameter_gradients():
    from copy import deepcopy

    from verl.workers.utils.losses import ppo_loss
    from verl.workers.utils.padding import no_padding_2_padding, response_to_nested

    torch.manual_seed(23)
    model = torch.nn.Sequential(torch.nn.Linear(4, 7), torch.nn.Dropout(0.0), torch.nn.LogSoftmax(-1))
    reference = deepcopy(model)
    features = torch.randn(23, 4)
    _, _, data = _fused_inputs()
    inputs = features.split([8, 5, 10])
    diagnostics = []
    losses = []
    for fused, net in [(False, reference), (True, model)]:
        total = 0.0
        for start, end in [(0, 1), (1, 3)]:
            micro = TensorDict(
                {
                    key: torch.nested.as_nested_tensor(list(value.unbind())[start:end], layout=torch.jagged)
                    if isinstance(value, torch.Tensor) and value.is_nested
                    else value
                    for key, value in data.items()
                },
                batch_size=[end - start],
            )
            if start == 0:
                micro["response_mask"] = _nested([[0] * 5])

            def forward(net=net, start=start, end=end):
                rows = [net(x)[:, 0] for x in inputs[start:end]]
                return {"log_probs": torch.nested.as_nested_tensor(rows, layout=torch.jagged)}

            net.eval()
            with torch.no_grad():
                old = no_padding_2_padding(forward()["log_probs"], micro).detach()
            net.train()
            output = forward()
            if fused:
                micro[opd.FUSED_KEY] = NonTensorData(True)
                micro[opd.IS_LEVEL_KEY] = NonTensorData("token")
                micro[opd.IS_THRESHOLD_KEY] = NonTensorData(5.0)
                loss, metrics = opd.opd_ppo_loss(_actor_config(), output, micro, diagnostics=diagnostics)
            else:
                padded = micro.select("teacher_log_probs", "rollout_log_probs", "response_mask").to_padded_tensor()
                advantage, weight, _ = opd.fused_advantage_and_is_weights(
                    old, padded["teacher_log_probs"], padded["rollout_log_probs"], padded["response_mask"], "token", 5.0
                )
                for key, value in {"old_log_probs": old, "advantages": advantage, "rollout_is_weights": weight}.items():
                    micro[key] = response_to_nested(value, micro["response_mask"])
                loss, metrics = ppo_loss(_actor_config(), output, micro)
            assert loss.requires_grad
            if start == 0:
                assert loss.item() == 0
            assert metrics["actor/pg_clipfrac"].values == [0]
            loss.backward()
            total += loss.detach()
        losses.append(total)
    torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)
    for actual, expected in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, expected.grad, rtol=0, atol=0)
    assert model[0].weight.grad.abs().sum() > 0
    assert opd.fused_batch_metrics(diagnostics)


def test_gc_freeze_retains_cycles_until_unfreeze_in_subprocess():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import gc, weakref
from recipe.phimm.agentic.opd import freeze_worker_gc
class Cycle: pass
obj = Cycle()
obj.cycle = obj
ref = weakref.ref(obj)
freeze_worker_gc()
del obj
gc.collect()
assert ref() is not None
gc.unfreeze()
gc.collect()
assert ref() is None
""",
        ],
        check=True,
    )


@pytest.mark.parametrize("fused", [False, True])
def test_worker_reports_whole_batch_metrics_and_clears_collector(monkeypatch, fused):
    chunks, whole = _diagnostic_chunks()
    worker = object.__new__(opd.OPDActorRolloutRefWorker)
    worker._opd_diagnostics = []
    worker.actor = SimpleNamespace(engine=SimpleNamespace(get_data_parallel_group=lambda: None))
    data = TensorDict({}, batch_size=[3])
    data[opd.FUSED_KEY] = NonTensorData(fused)

    def train(self, batch):
        if fused:
            self._opd_diagnostics.extend(chunks)
        return opd.tu.get_tensordict({}, {"metrics": {"loss": [1.0]}})

    monkeypatch.setattr(opd.ActorRolloutRefWorker, "update_actor", train)
    output = worker.update_actor(data)
    metrics = opd.tu.get(output, "metrics")
    assert metrics["loss"] == [1.0]
    if fused:
        for key, value in opd.fused_batch_metrics([whole]).items():
            assert metrics[key] == [pytest.approx(value)]
    else:
        assert metrics == {"loss": [1.0]}
    assert worker._opd_diagnostics == []


def test_actual_zero_dropout_cascades_encoder_is_rejected(monkeypatch):
    _, config = _audited_audio_model(monkeypatch)
    from hf_qwen35_audio.audio_embedding import AudioEmbedding

    config.audio_processor = {
        "name": "cascades",
        "config": {
            "input_size": 8,
            "attention_dim": 8,
            "attention_heads": 2,
            "linear_units": 16,
            "num_blocks": 1,
            "dropout_rate": 0.0,
            "chunk_size": 3,
            "left_chunk": 0,
            "depthwise_seperable_out_channel": 8,
            "encoder_embedding_config": {"input_size": 8},
            "activation": "swish",
            "conv_activation": "swish",
        },
    }
    module = AudioEmbedding(
        config, **{key: value for key, value in config.embd_layer.items() if key != "embedding_cls"}
    )
    assert all(child.p == 0 for child in module.modules() if isinstance(child, torch.nn.Dropout))
    with pytest.raises(ValueError, match="audited flash/lightpatch"):
        opd.validate_fused_model(module, config)
