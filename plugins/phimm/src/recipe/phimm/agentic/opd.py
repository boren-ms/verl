"""ASR on-policy distillation (OPD) with the teacher on the student's GPUs.

The teacher is a forward-only FSDP engine inside the actor worker, configured like a non-LoRA
reference model (``actor_rollout_ref.ref``). After the old log-prob stage it scores each sample
as its native format header followed by the student's body tokens (option d, see
``recipe.phimm.agentic.distill``). The advantage of body token t is
``clamp(log p_teacher(y_t) - log p_student_old(y_t), -10, 10)`` and the actor trains with the
standard RL policy loss.

With ``opd.fused_old_log_prob`` (one update per step: batch = mini-batch, one epoch) the separate
old log-prob forward is skipped. Before the optimizer step pi_old = pi_theta, so the actor update's
own forward gives log p_student_old: ``opd_ppo_loss`` takes it detached and computes the advantage
and the token IS weights from it, then runs the same policy loss with ``old_log_prob = sg[log_prob]``.
"""

import gc
import json
import os
from copy import deepcopy
from functools import partial

import blobfile as bf
import torch
import transfer_queue as tq
from omegaconf import open_dict
from tensordict import NonTensorData, TensorDict
from transfer_queue import KVBatchMeta

from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
from verl.trainer.ppo.rollout_corr_helper import compute_offpolicy_metrics, compute_rollout_correction_weights
from verl.utils import tensordict_utils as tu
from verl.utils.config import omega_conf_to_dataclass
from verl.workers.engine_workers import ActorRolloutRefWorker, TrainingWorkerConfig
from verl.workers.utils.losses import ppo_loss
from verl.workers.utils.padding import no_padding_2_padding, response_from_nested, response_to_nested

ADVANTAGE_CLAMP = 10.0
TEACHER_INPUT_FIELDS = ["prompts", "responses", "response_mask", "position_ids", "multi_modal_inputs", "extra_fields"]
# Batch metadata (``extra_info``) that switches ``opd_ppo_loss`` to the fused path, and its token IS settings.
FUSED_KEY, IS_LEVEL_KEY, IS_THRESHOLD_KEY = "opd_fused_old_log_prob", "opd_rollout_is", "opd_rollout_is_threshold"


def _nested(tensors):
    return torch.nested.as_nested_tensor(tensors, layout=torch.jagged)


def teacher_training_config(actor_rollout_ref, teacher_path) -> TrainingWorkerConfig:
    """The engine config of a non-LoRA reference model, with the teacher's weights in bf16."""
    model = deepcopy(actor_rollout_ref.model)
    with open_dict(model):
        model.path = teacher_path
        model.lora_rank = 0
    model_config = omega_conf_to_dataclass(model)
    # As ActorRolloutRefWorker.init_model converts actor_rollout_ref.ref.
    ref = deepcopy(actor_rollout_ref.ref)
    with open_dict(ref):
        ref.ppo_mini_batch_size = actor_rollout_ref.actor.ppo_mini_batch_size
        ref.ppo_micro_batch_size = ref.pop("log_prob_micro_batch_size", None)
        ref.ppo_micro_batch_size_per_gpu = ref.pop("log_prob_micro_batch_size_per_gpu", None)
        ref.use_dynamic_bsz = ref.pop("log_prob_use_dynamic_bsz", False)
        ref.ppo_max_token_len_per_gpu = ref.pop("log_prob_max_token_len_per_gpu", None)
        ref.fsdp_config.model_dtype = "bfloat16"
    ref_config = omega_conf_to_dataclass(ref)
    config = TrainingWorkerConfig(
        model_type="language_model",
        model_config=model_config,
        engine_config=ref_config.engine,
        optimizer_config=ref_config.optim,
        checkpoint_config=ref_config.checkpoint,
    )
    config.engine_config.use_dynamic_bsz = ref.use_dynamic_bsz
    config.engine_config.infer_max_token_len_per_gpu = ref.ppo_max_token_len_per_gpu
    config.engine_config.infer_micro_batch_size_per_gpu = ref.ppo_micro_batch_size_per_gpu
    config.engine_config.use_remove_padding = model.use_remove_padding
    return config


def build_teacher_batch(data: TensorDict) -> tuple[TensorDict, list[int]]:
    """The teacher's input: prompt + ``opd_teacher_prefix`` + the student's body tokens.

    Returns the batch and, per sample, the number of student header tokens it replaces.
    """
    input_ids, positions, responses, skips = [], [], [], []
    for prompt, response, mask, position, extra in zip(
        data["prompts"].unbind(),
        data["responses"].unbind(),
        data["response_mask"].unbind(),
        data["position_ids"].unbind(),
        list(data["extra_fields"]),
        strict=True,
    ):
        prefix, skip = extra.get("opd_teacher_prefix", []), extra.get("asr_format_len", 0)
        if not mask.any():  # padding or a header-only response: no body token to score
            prefix, skip = [], 0
        teacher_response = torch.cat([torch.tensor(prefix, dtype=response.dtype), response[skip:]])
        prompt_position = position[..., : prompt.numel()]
        steps = torch.arange(1, teacher_response.numel() + 1, dtype=position.dtype)
        input_ids.append(torch.cat([prompt, teacher_response]))
        positions.append(torch.cat([prompt_position, prompt_position[..., -1:] + steps], dim=-1))
        responses.append(teacher_response)
        skips.append(skip)
    teacher = TensorDict(
        {
            "prompts": data["prompts"],
            "responses": _nested(responses),
            "input_ids": _nested(input_ids),
            "position_ids": _nested(positions),
            "response_mask": _nested([torch.ones_like(r) for r in responses]),
            "multi_modal_inputs": data["multi_modal_inputs"],
        },
        batch_size=[len(skips)],
    )
    teacher["loss_mask"] = teacher["response_mask"]
    for key in data.keys():  # batch metadata: temperature, calculate_entropy, ...
        if isinstance(data.get(key), NonTensorData):
            teacher[key] = data.get(key)
    return teacher, skips


def teacher_log_probs_for_student(log_probs, teacher: TensorDict, data: TensorDict, skips) -> torch.Tensor:
    """Teacher log-probs on the student's response tokens (zero on the replaced header)."""
    teacher_response = response_from_nested(log_probs, teacher["response_mask"]).unbind()
    rows = []
    for row, response, skip in zip(teacher_response, data["responses"].unbind(), skips, strict=True):
        body = response.numel() - skip
        rows.append(torch.cat([row.new_zeros(skip), row[row.numel() - body :]]).float().cpu())
    return _nested(rows)


def fused_advantage_and_is_weights(log_prob, teacher_log_probs, rollout_log_probs, response_mask, level, threshold):
    """The advantage and token IS weights of the unfused path, with ``log_prob`` as log p_student_old.

    As ``compute_advantage`` and the trainer's rollout correction (``compute_rollout_correction_weights``
    on ``old_log_probs - rollout_log_probs``, no rejection sampling, no batch normalization).
    """
    old = log_prob.detach()
    advantages = (teacher_log_probs - old).clamp(-ADVANTAGE_CLAMP, ADVANTAGE_CLAMP) * response_mask
    if not response_mask.any():
        # A local padding micro-batch is valid. Keep the original differentiable PPO loss.
        return advantages, None if level is None or threshold is None else torch.zeros_like(old), {}
    if level is None or threshold is None:  # rollout correction without IS weights
        return advantages, None, {}
    weights, metrics = compute_rollout_correction_weights(
        log_ratio=old - rollout_log_probs,
        response_mask=response_mask,
        rollout_is=level,
        rollout_is_threshold=threshold,
        rollout_is_batch_normalize=False,
    )
    return advantages, weights, metrics


def opd_ppo_loss(config, model_output, data: TensorDict, dp_group=None, diagnostics=None, validate_model=None):
    """``ppo_loss``; with ``opd_fused_old_log_prob`` the old log-prob, advantage and token IS weights
    come from this forward's detached log-probs (pi_old = pi_theta: one update per step)."""
    if not tu.get_non_tensor_data(data, FUSED_KEY, False):
        return ppo_loss(config, model_output, data, dp_group)
    if validate_model is not None:
        validate_model()
    log_prob = no_padding_2_padding(model_output["log_probs"], data).detach()
    padded = data.select("response_mask", "teacher_log_probs", "rollout_log_probs").to_padded_tensor()
    mask = padded["response_mask"]
    assert log_prob.shape == mask.shape, (log_prob.shape, mask.shape)
    advantages, weights, _ = fused_advantage_and_is_weights(
        log_prob,
        padded["teacher_log_probs"].to(log_prob),
        padded["rollout_log_probs"].to(log_prob),
        mask.to(log_prob.dtype),
        tu.get_non_tensor_data(data, IS_LEVEL_KEY, None),
        tu.get_non_tensor_data(data, IS_THRESHOLD_KEY, None),
    )
    if model_output.get("entropy") is not None:
        # actor/entropy as the old log-prob forward reported it; no gradient (entropy_coeff is 0).
        model_output = {**model_output, "entropy": model_output["entropy"].detach()}
    nested_mask = data["response_mask"]
    fused = data.copy()
    fused["old_log_probs"] = response_to_nested(log_prob, nested_mask)
    fused["advantages"] = response_to_nested(advantages, nested_mask)
    if weights is not None:
        fused["rollout_is_weights"] = response_to_nested(weights, nested_mask)
    loss, metrics = ppo_loss(config, model_output, fused, dp_group)
    if diagnostics is not None:
        diagnostics.append(
            (
                log_prob.cpu(),
                padded["rollout_log_probs"].detach().cpu(),
                mask.detach().cpu(),
                tu.get_non_tensor_data(data, IS_LEVEL_KEY, None),
                tu.get_non_tensor_data(data, IS_THRESHOLD_KEY, None),
            )
        )
    return loss, metrics


def fused_offpolicy_metrics(log_prob, rollout_log_probs, response_mask) -> dict:
    """The trainee-vs-rollout metrics of the old log-prob stage (``compute_offpolicy_metrics``, the
    ``training/rollout_probs_diff_*`` of ``calculate_debug_metrics``), from this forward's log-probs."""
    old, rollout, mask = log_prob.detach().float(), rollout_log_probs.float(), response_mask.bool()
    if not mask.any():
        return {}
    metrics = compute_offpolicy_metrics(old_log_prob=old, rollout_log_prob=rollout, response_mask=mask.float())
    diff = (old.exp() - rollout.exp()).abs()[mask]
    metrics["training/rollout_probs_diff_mean"] = diff.mean().item()
    metrics["training/rollout_probs_diff_max"] = diff.max().item()
    return metrics


def fused_batch_metrics(chunks, dp_group=None):
    """Reconstruct the original whole-batch diagnostics once after gradient accumulation.

    Gather response log-probs only (never logits or audio). All DP ranks enter once, even
    with different micro-batch counts; nonlinear statistics and minima are computed globally.
    """
    if dp_group is not None:
        gathered = [None] * torch.distributed.get_world_size(dp_group)
        torch.distributed.all_gather_object(gathered, chunks, group=dp_group)
        chunks = [chunk for rank_chunks in gathered for chunk in rank_chunks]
    if not chunks:
        return {}
    level, threshold = chunks[0][3:]
    assert all(chunk[3:] == (level, threshold) for chunk in chunks)
    width = max(chunk[0].shape[1] for chunk in chunks)
    old, rollout, mask = [
        torch.cat([torch.nn.functional.pad(chunk[i].float(), (0, width - chunk[i].shape[1])) for chunk in chunks])
        for i in range(3)
    ]
    if not mask.any():
        return {}
    _, _, is_metrics = fused_advantage_and_is_weights(old, old, rollout, mask, level, threshold)
    metrics = {**is_metrics, **fused_offpolicy_metrics(old, rollout, mask)}
    return {key if "/" in key else f"rollout_corr/{key}": value for key, value in metrics.items()}


def validate_fused_model(module, hf_config):
    """Fail closed outside the audited Qwen3.5 Audio model and zero-dropout LoRA.

    This checks the loaded config and modules, after overrides and PEFT construction;
    it covers functional attention dropout as well as nn.Dropout/LoRA dropout.
    """
    from recipe.phimm.agentic.distill import nonzero_training_randomness

    if getattr(hf_config, "model_type", None) != "qwen3_5_audio":
        raise ValueError("opd.fused_old_log_prob requires audited qwen3_5_audio model")
    audio_config = getattr(hf_config, "audio_processor", None) or {}
    embedding = getattr(hf_config, "embd_layer", None)
    encoder_config = audio_config.get("config", {})
    if not (
        audio_config.get("name") == "flash"
        and encoder_config.get("frontend_type", "lightpatch") == "lightpatch"
        and encoder_config.get("causal", False) is False
        and encoder_config.get("ffn_activation", "swiglu") == "swiglu"
        and isinstance(embedding, dict)
        and embedding.get("embedding_cls") == "audio"
        and embedding.get("projection_cls", "linear") in ("linear", "mlp")
        and embedding.get("downsample_rate", 1) == 1
        and not embedding.get("use_conv_downsample", False)
        and not embedding.get("use_qformer", False)
        and embedding.get("ctc_weight", 0) == 0
    ):
        raise ValueError(
            "opd.fused_old_log_prob requires audited flash/lightpatch audio backend "
            "without CTC or post-encoder subsampling"
        )
    from hf_qwen35_audio.audio_embedding import AudioEmbedding
    from hf_qwen35_audio.flash_encoder import FlashEncoder, LightPatchEncoder

    audio_modules = [child for child in module.modules() if isinstance(child, AudioEmbedding)]
    if not audio_modules or any(
        not isinstance(child.encoder, FlashEncoder)
        or not isinstance(child.encoder.frontend, LightPatchEncoder)
        or child.encoder.causal
        or child.encoder.ffn_activation != "swiglu"
        or child.qformer is not None
        or child.conv_ds is not None
        or child.ctc_weight != 0
        or child.linear_downsample_rate != 1
        for child in audio_modules
    ):
        raise ValueError("opd.fused_old_log_prob requires actual audited FlashEncoder/AudioEmbedding modules")
    failures = nonzero_training_randomness(hf_config)
    for name, child in module.named_modules():
        if isinstance(child, torch.nn.modules.dropout._DropoutNd) and child.p != 0:
            failures.append(name)
        if isinstance(child, torch.nn.modules.batchnorm._BatchNorm):
            failures.append(name)
        failures.extend(nonzero_training_randomness(vars(child), name))
    if failures:
        raise ValueError(f"opd.fused_old_log_prob requires deterministic eval/train forward: {failures}")


def freeze_worker_gc():
    """Process-wide freeze for long-lived workers without model teardown/rebuild.

    Frozen cycles survive ordinary collect even after losing external references. Worker
    teardown therefore relies on process exit. Adding model rebuild or fork requires a
    fresh review of parent/child gc.unfreeze timing; do not unfreeze on every sync.
    """
    gc.collect()
    gc.freeze()


class OPDActorRolloutRefWorker(ActorRolloutRefWorker):
    """The actor worker plus the OPD teacher, sharded over the same GPUs."""

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        teacher_path = self.distillation_config.teacher_models.teacher_model.model_path
        teacher_config = teacher_training_config(self.config, teacher_path)
        self.teacher = self.ref_worker_cls(config=teacher_config)
        self.teacher.reset()
        self.set_dispatch_collect(mesh_name="teacher", **self.teacher.get_dispatch_collect())
        super().init_model()
        # Plain ppo_loss unless the batch carries opd_fused_old_log_prob.
        self._opd_fused_validated = False
        self._opd_diagnostics = []
        self.loss_fn = partial(
            opd_ppo_loss,
            config=self.loss_fn.keywords["config"],
            diagnostics=self._opd_diagnostics,
            validate_model=self._validate_fused_model,
        )
        self.actor.set_loss_fn(self.loss_fn)
        if os.environ.get("PHIMM_GC_FREEZE", "0") == "1":
            # The models, engines and rollout server handles are built: move them out of the
            # collector's reach, so the gc.collect() of every weight-sync cleanup scans only new objects.
            freeze_worker_gc()

    def _validate_fused_model(self):
        if not self._opd_fused_validated:
            validate_fused_model(self.actor.engine.module, self.actor.model_config.hf_config)
            self._opd_fused_validated = True

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    def update_actor(self, data: TensorDict) -> TensorDict:
        if not tu.get_non_tensor_data(data, FUSED_KEY, False):
            return super().update_actor(data)
        self._opd_diagnostics.clear()
        try:
            output = super().update_actor(data)
            metrics = fused_batch_metrics(self._opd_diagnostics, self.actor.engine.get_data_parallel_group())
            if output is not None:
                tu.get(output, "metrics").update({key: [value] for key, value in metrics.items()})
            return output
        finally:
            self._opd_diagnostics.clear()

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="teacher"))
    def compute_teacher_log_prob(self, data: TensorDict) -> TensorDict:
        teacher, skips = build_teacher_batch(data)
        output = self.teacher.infer_batch(teacher)
        if output is None:
            return None
        log_probs = teacher_log_probs_for_student(output["log_probs"], teacher, data, skips)
        return TensorDict({"teacher_log_probs": log_probs}, batch_size=[len(skips)])


def compute_advantage(actor_rollout_wg, batch: KVBatchMeta, rollout_correction=None) -> None:
    """Score the batch with the teacher, then set ``advantages`` (and ``returns``) to
    ``clamp(teacher - old log-prob, -10, 10)`` on body tokens.

    With ``rollout_correction`` (the fused path: no old log-prob forward) the actor update computes the
    advantage itself (``opd_ppo_loss``); ``advantages`` here use the rollout log-probs and only feed
    the step metrics.
    """
    # Teacher log-probs at temperature 1, as vLLM prompt_logprobs of a teacher server.
    extra_info = {**batch.extra_info, "calculate_entropy": False, "compute_loss": False, "temperature": 1.0}
    request = KVBatchMeta(
        keys=batch.keys,
        tags=batch.tags,
        partition_id=batch.partition_id,
        fields=TEACHER_INPUT_FIELDS,
        extra_info=extra_info,
    )
    actor_rollout_wg.compute_teacher_log_prob(request)
    student = "old_log_probs" if rollout_correction is None else "rollout_log_probs"
    fields = ["response_mask", student, "teacher_log_probs"]
    data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)
    padded = data.to_padded_tensor()
    log_ratio = padded["teacher_log_probs"] - padded[student]
    advantages = log_ratio.clamp(-ADVANTAGE_CLAMP, ADVANTAGE_CLAMP) * padded["response_mask"]
    advantages = response_to_nested(advantages, data["response_mask"])
    output = TensorDict({"advantages": advantages, "returns": advantages}, batch_size=len(batch))
    tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=output)
    if rollout_correction is not None:
        batch.extra_info[FUSED_KEY] = True
        batch.extra_info[IS_LEVEL_KEY] = rollout_correction.get("rollout_is", None)
        batch.extra_info[IS_THRESHOLD_KEY] = rollout_correction.get("rollout_is_threshold", 2.0)


DUMP_FIELDS = [
    "prompts",
    "responses",
    "response_mask",
    "old_log_probs",
    "teacher_log_probs",
    "advantages",
    "extra_fields",
]


def _scalar_fields(record):
    return {key: value for key, value in record.items() if isinstance(value, str | int | float | bool)}


def dump_opd_batch(batch: KVBatchMeta, tokenizer, path: str, first_tokens: int = 4) -> None:
    """Write one JSON line per sample: the teacher prefix and the first body tokens' log-probs.

    For pre-flight checks (``opd.dump_steps``): a misaligned teacher header shows up as a very
    low teacher log-prob on the first body token; ``adv_outside_body`` must be 0.
    """
    data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=DUMP_FIELDS)
    lines = []
    for tag, prompt, response, mask, old, teacher, adv, extra in zip(
        batch.tags,
        data["prompts"].unbind(),
        data["responses"].unbind(),
        data["response_mask"].unbind(),
        data["old_log_probs"].unbind(),
        data["teacher_log_probs"].unbind(),
        data["advantages"].unbind(),
        list(data["extra_fields"]),
        strict=True,
    ):
        if tag.get("is_padding", False):
            continue
        body = mask.nonzero().flatten().tolist()
        head = body[:first_tokens]
        response_ids = response.tolist()
        lines.append(
            json.dumps(
                {
                    **_scalar_fields(extra.get("reward_extra_info", {})),
                    **{k: v for k, v in _scalar_fields(extra).items() if k.startswith("asr_")},
                    "prompt_tail": tokenizer.decode(prompt.tolist()[-160:], skip_special_tokens=False),
                    "response": tokenizer.decode(response_ids, skip_special_tokens=False),
                    "student_header": tokenizer.decode(response_ids[: extra.get("asr_format_len", 0)]),
                    "teacher_prefix": tokenizer.decode(extra.get("opd_teacher_prefix", [])),
                    "body_len": len(body),
                    "last_body_token": tokenizer.decode(response_ids[body[-1] : body[-1] + 1]) if body else None,
                    "first_body_tokens": [tokenizer.decode([response_ids[i]]) for i in head],
                    "teacher_lp_first": [round(teacher[i].item(), 3) for i in head],
                    "old_lp_first": [round(old[i].item(), 3) for i in head],
                    "adv_first": [round(adv[i].item(), 3) for i in head],
                    "teacher_lp_body_mean": round(teacher[body].mean().item(), 4) if body else None,
                    "teacher_lp_body_min": round(teacher[body].min().item(), 3) if body else None,
                    "adv_body_mean": round(adv[body].mean().item(), 4) if body else None,
                    "adv_outside_body": round(adv[mask == 0].abs().sum().item(), 6),
                },
                ensure_ascii=False,
            )
        )
    bf.write_bytes(path, ("\n".join(lines) + "\n").encode())
