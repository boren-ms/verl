"""Helpers for ASR knowledge distillation on the agentic V1 trainer.

Two modes share these helpers:

* Offline KD (``asr.teacher_forced=true``): the student does not generate. Its
  training response is the formatted (teacher pseudo-label) target, and the teacher
  scores the same tokens. The actor loss is
  ``distillation_loss_coef * forward_kl_topk + ce_loss_coef * CE``.
* On-policy distillation (OPD): the student samples, and the teacher scores the
  sampled tokens. The per-token advantage is the negative reverse KL estimate
  ``-(log p_student(y_t) - log p_teacher(y_t))`` (``loss_mode=k1``,
  ``use_policy_gradient=true``).

The student trains on HF-processor-expanded prompt IDs, while vLLM receives the
unexpanded audio marker. The teacher rows are therefore realigned to the student
sequence by response position rather than by absolute position.
"""

from __future__ import annotations

import torch


def teacher_forced_response_ids(tokenizer, chat, messages, target, chat_template_kwargs=None):
    """Tokenize an assistant target exactly as the ASR SFT dataset does.

    The prompt prefix is rendered with an assistant generation prompt; the full
    conversation appends ``target`` as the assistant turn. The suffix tokens are
    truncated after the first end-of-turn token, matching what vLLM returns when a
    sampled response stops on EOS.
    """
    if not isinstance(target, str) or not target:
        raise ValueError("Teacher-forced ASR requires a nonempty reward_model.gt_output target")
    kwargs = dict(chat_template_kwargs or {})
    prefix = chat.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **kwargs)
    full = chat.apply_chat_template(
        [*messages, {"role": "assistant", "content": target}],
        add_generation_prompt=False,
        tokenize=False,
        **kwargs,
    )
    if not full.startswith(prefix):
        raise ValueError("Chat template changes the prompt when adding the assistant target")
    response_ids = tokenizer.encode(full[len(prefix) :], add_special_tokens=False)
    eos = tokenizer.eos_token_id
    if eos is not None and eos in response_ids:
        response_ids = response_ids[: response_ids.index(eos) + 1]
    if not response_ids:
        raise ValueError("Teacher-forced ASR target has no assistant tokens")
    return response_ids


def align_teacher_rows(
    teacher_ids: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    student_prompt_len: int,
    response_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map teacher next-token rows onto the student's (prompt + response) positions.

    vLLM ``prompt_logprobs`` rows are shifted so that row ``r`` holds the teacher
    distribution for token ``r + 1``; the final row is a dummy. The teacher's prompt
    length may differ from the student's HF-expanded prompt length (audio placeholder
    expansion), but both sequences end with the same ``response_len`` tokens. The
    row predicting response token ``j`` is ``P - 1 + j`` in either sequence, where
    ``P`` is that sequence's prompt length.

    Returns tensors of shape ``(student_prompt_len + response_len, K)``. Rows that do
    not predict a response token are zero (id 0, logprob 0); they are masked out of
    every distillation loss by ``response_mask``.
    """
    if teacher_ids.shape != teacher_logprobs.shape or teacher_ids.dim() != 2:
        raise ValueError(
            f"Teacher rows must be matching (L, K) tensors: {teacher_ids.shape=}, {teacher_logprobs.shape=}"
        )
    if response_len <= 0 or student_prompt_len <= 0:
        raise ValueError(f"Invalid lengths: {student_prompt_len=}, {response_len=}")
    teacher_len = teacher_ids.shape[0]
    teacher_prompt_len = teacher_len - response_len
    if teacher_prompt_len <= 0:
        raise ValueError(f"Teacher returned {teacher_len} rows for a {response_len}-token response")
    total = student_prompt_len + response_len
    ids = teacher_ids.new_zeros((total, teacher_ids.shape[1]))
    logprobs = teacher_logprobs.new_zeros((total, teacher_logprobs.shape[1]))
    src = slice(teacher_prompt_len - 1, teacher_prompt_len - 1 + response_len)
    dst = slice(student_prompt_len - 1, student_prompt_len - 1 + response_len)
    ids[dst] = teacher_ids[src]
    logprobs[dst] = teacher_logprobs[src]
    # The last teacher row is the dummy pad for "after the final token"; keep it zero.
    ids[-1] = 0
    logprobs[-1] = 0.0
    return ids, logprobs
