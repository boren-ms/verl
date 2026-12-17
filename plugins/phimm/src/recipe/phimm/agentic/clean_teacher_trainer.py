"""V1 ASR trainer that applies clean-teacher distillation or reference SFT advantages."""

import torch
import transfer_queue as tq
from tensordict import TensorDict

from recipe.phimm.agentic.clean_teacher import (
    TEACHER_FIELD,
    combine_advantages,
    distill_token_rewards,
    masked_stats,
    teacher_options,
)
from recipe.phimm.agentic.trainer import ASRTrainerSync


def _nested(rows):
    return torch.nested.as_nested_tensor(rows, layout=torch.jagged)


def distill_rows(advantages, masks, students, extras, paddings, *, wer_weight, distill_coef):
    """Combine per-sample WER advantages with clean-teacher token rewards.

    Returns the new advantage rows, the reward rows and the teacher rows (padding
    samples keep their WER advantage and contribute zero reward).
    """
    new_rows, reward_rows, teacher_rows = [], [], []
    for index, (advantage, mask, student, extra, padding) in enumerate(
        zip(advantages, masks, students, extras, paddings, strict=True)
    ):
        if padding:
            zeros = torch.zeros_like(advantage)
            new_rows.append(advantage * wer_weight)
            reward_rows.append(zeros)
            teacher_rows.append(zeros)
            continue
        values = (extra or {}).get(TEACHER_FIELD)
        if values is None:
            raise ValueError(f"Sample {index} has no clean-teacher log probabilities")
        teacher = torch.tensor(values, dtype=advantage.dtype)
        if teacher.shape != advantage.shape or student.shape != advantage.shape:
            raise ValueError(
                f"Sample {index}: teacher {tuple(teacher.shape)}, student {tuple(student.shape)}, "
                f"advantage {tuple(advantage.shape)} differ"
            )
        reward = distill_token_rewards(teacher, student.to(advantage.dtype), mask)
        new_rows.append(combine_advantages(advantage, reward, mask, wer_weight=wer_weight, distill_coef=distill_coef))
        reward_rows.append(reward)
        teacher_rows.append(teacher)
    return new_rows, reward_rows, teacher_rows


class CleanTeacherTrainerSync(ASRTrainerSync):
    def _compute_advantage(self, batch, metrics):
        options = teacher_options(self.config)
        if options["mode"] == "sft":
            return self._sft_advantage(batch, metrics)
        batch = super()._compute_advantage(batch, metrics)
        if options["mode"] != "distill":
            return batch
        fields = ["advantages", "response_mask", "old_log_probs", "rollout_log_probs", "extra_fields"]
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)
        advantages = list(data["advantages"].unbind())
        masks = list(data["response_mask"].unbind())
        old = list(data["old_log_probs"].unbind())
        rollout = list(data["rollout_log_probs"].unbind())
        students = rollout if options["student_logprob"] == "rollout" else old
        extras = list(data["extra_fields"])
        paddings = [bool(tag.get("is_padding", False)) for tag in batch.tags]
        new_rows, reward_rows, teacher_rows = distill_rows(
            advantages,
            masks,
            students,
            extras,
            paddings,
            wer_weight=float(options["wer_weight"]),
            distill_coef=float(options["distill_coef"]),
        )
        tq.kv_batch_put(
            keys=batch.keys,
            partition_id=batch.partition_id,
            fields=TensorDict({"advantages": _nested(new_rows)}, batch_size=len(batch)),
        )
        live = [index for index, padding in enumerate(paddings) if not padding]
        if live:
            mask = torch.cat([masks[i].bool() for i in live])
            teacher = torch.cat([teacher_rows[i] for i in live])
            reward = torch.cat([reward_rows[i] for i in live])
            wer = torch.cat([advantages[i].float() for i in live])
            combined = torch.cat([new_rows[i].float() for i in live])
            reward_old = torch.cat([(teacher_rows[i] - old[i].float()) for i in live])
            metrics.update(masked_stats(reward, mask, "clean_teacher/token_reward"))
            metrics.update(masked_stats(reward_old, mask, "clean_teacher/token_reward_vs_old_logprob"))
            metrics.update(masked_stats(teacher, mask, "clean_teacher/teacher_logprob"))
            metrics.update(masked_stats(wer, mask, "clean_teacher/wer_advantage"))
            metrics.update(masked_stats(combined, mask, "clean_teacher/advantage"))
            sums = torch.stack([reward_rows[i][masks[i].bool()].sum() for i in live])
            metrics["clean_teacher/seq_reward_sum_mean"] = sums.mean().item()
            metrics["clean_teacher/wer_weight"] = float(options["wer_weight"])
            metrics["clean_teacher/distill_coef"] = float(options["distill_coef"])
        return batch

    def _sft_advantage(self, batch, metrics):
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["response_mask"])
        masks = list(data["response_mask"].unbind())
        paddings = [bool(tag.get("is_padding", False)) for tag in batch.tags]
        rows = [
            torch.zeros(len(mask), dtype=torch.float32) if padding else mask.to(torch.float32)
            for mask, padding in zip(masks, paddings, strict=True)
        ]
        fields = TensorDict({"advantages": _nested(rows), "returns": _nested([r.clone() for r in rows])}, len(batch))
        batch = tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=fields)
        metrics["clean_teacher/sft_tokens"] = float(
            sum(int(m.sum()) for m, p in zip(masks, paddings, strict=True) if not p)
        )
        return batch
