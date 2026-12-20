"""ASR on-policy distillation (OPD) with the teacher on the student's GPUs.

The teacher is a forward-only FSDP engine inside the actor worker, configured like a non-LoRA
reference model (``actor_rollout_ref.ref``). After the old log-prob stage it scores each sample
as its native format header followed by the student's body tokens (option d, see
``recipe.phimm.agentic.distill``). The advantage of body token t is
``clamp(log p_teacher(y_t) - log p_student_old(y_t), -10, 10)`` and the actor trains with the
standard RL policy loss.
"""

from copy import deepcopy

import torch
import transfer_queue as tq
from omegaconf import open_dict
from tensordict import NonTensorData, TensorDict
from transfer_queue import KVBatchMeta

from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
from verl.utils.config import omega_conf_to_dataclass
from verl.workers.engine_workers import ActorRolloutRefWorker, TrainingWorkerConfig
from verl.workers.utils.padding import response_from_nested, response_to_nested

ADVANTAGE_CLAMP = 10.0
TEACHER_INPUT_FIELDS = ["prompts", "responses", "response_mask", "position_ids", "multi_modal_inputs", "extra_fields"]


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

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="teacher"))
    def compute_teacher_log_prob(self, data: TensorDict) -> TensorDict:
        teacher, skips = build_teacher_batch(data)
        output = self.teacher.infer_batch(teacher)
        if output is None:
            return None
        log_probs = teacher_log_probs_for_student(output["log_probs"], teacher, data, skips)
        return TensorDict({"teacher_log_probs": log_probs}, batch_size=[len(skips)])


def compute_advantage(actor_rollout_wg, batch: KVBatchMeta) -> None:
    """Score the batch with the teacher, then set ``advantages`` (and ``returns``) to
    ``clamp(teacher - old log-prob, -10, 10)`` on body tokens."""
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
    fields = ["response_mask", "old_log_probs", "teacher_log_probs"]
    data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)
    padded = data.to_padded_tensor()
    log_ratio = padded["teacher_log_probs"] - padded["old_log_probs"]
    advantages = log_ratio.clamp(-ADVANTAGE_CLAMP, ADVANTAGE_CLAMP) * padded["response_mask"]
    advantages = response_to_nested(advantages, data["response_mask"])
    output = TensorDict({"advantages": advantages, "returns": advantages}, batch_size=len(batch))
    tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=output)
