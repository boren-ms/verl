# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""Batch layout helpers for a colocated distillation teacher.

A colocated teacher is a forward-only engine on the actor's GPUs. It scores a whole training
batch after rollout instead of one vLLM request per sample. Each sample carries

* ``teacher_responses``: the response tokens the teacher sees after the student's prompt. By
  default this is the student's own response; a recipe may replace a leading part of it (e.g. a
  format header) with the teacher's native tokens.
* ``teacher_response_skip``: the number of leading student response tokens that have no teacher
  row (the replaced part). The remaining ``R - skip`` student tokens must equal the last
  ``R - skip`` teacher response tokens.

The teacher's log-probs are mapped back onto the student's (prompt + response) rows in the same
layout as vLLM ``prompt_logprobs``: row ``r`` scores token ``r + 1``; rows that do not score a
scored body token are zero and are masked by ``response_mask``.
"""

from __future__ import annotations

import torch
from tensordict import NonTensorData, TensorDict

TEACHER_INPUT_FIELDS = [
    "prompts",
    "responses",
    "position_ids",
    "multi_modal_inputs",
    "teacher_responses",
    "teacher_response_skip",
]


def _nested(tensors: list[torch.Tensor]) -> torch.Tensor:
    return torch.nested.as_nested_tensor(tensors, layout=torch.jagged)


def _continue_positions(prompt_positions: torch.Tensor, length: int) -> torch.Tensor:
    """Positions of ``length`` text tokens appended after a prompt (1D or multi-axis rope)."""
    last = prompt_positions[..., -1:]
    steps = torch.arange(1, length + 1, dtype=prompt_positions.dtype, device=prompt_positions.device)
    return torch.cat([prompt_positions, last + steps], dim=-1)


def build_teacher_batch(data: TensorDict) -> tuple[TensorDict, list[tuple[int, int, int, int]]]:
    """Build the teacher's forward batch from a student batch.

    Returns the teacher TensorDict (``input_ids = prompt + teacher_responses``) and, per sample,
    ``(prompt_len, response_len, teacher_response_len, skip)`` for ``teacher_rows_to_student``.
    """
    prompts = data["prompts"].unbind()
    responses = data["responses"].unbind()
    teacher_responses = data["teacher_responses"].unbind()
    skips = data["teacher_response_skip"].reshape(-1).tolist()
    position_ids = data["position_ids"].unbind()
    if not (len(prompts) == len(responses) == len(teacher_responses) == len(skips) == len(position_ids)):
        raise ValueError("Colocated teacher batch fields have different batch sizes")

    input_ids, positions, masks, layout = [], [], [], []
    for prompt, response, teacher_response, skip, position in zip(
        prompts, responses, teacher_responses, skips, position_ids, strict=True
    ):
        prompt_len, response_len, teacher_len = prompt.numel(), response.numel(), teacher_response.numel()
        body_len = response_len - skip
        if skip < 0 or body_len < 0 or teacher_len < body_len:
            raise ValueError(f"Invalid teacher layout: {prompt_len=}, {response_len=}, {teacher_len=}, {skip=}")
        if body_len and not torch.equal(teacher_response[teacher_len - body_len :], response[skip:]):
            raise ValueError("Teacher response must end with the student's scored response tokens")
        input_ids.append(torch.cat([prompt, teacher_response]))
        positions.append(_continue_positions(position[..., :prompt_len], teacher_len))
        masks.append(torch.ones(teacher_len, dtype=torch.int64))
        layout.append((prompt_len, response_len, teacher_len, skip))

    teacher = TensorDict(
        {
            "prompts": data["prompts"],
            "responses": _nested(list(teacher_responses)),
            "input_ids": _nested(input_ids),
            "position_ids": _nested(positions),
            "response_mask": _nested(masks),
            "loss_mask": _nested([m.clone() for m in masks]),
        },
        batch_size=[len(layout)],
    )
    if "multi_modal_inputs" in data.keys():
        teacher["multi_modal_inputs"] = data["multi_modal_inputs"]
    # Batch-level metadata (temperature, calculate_entropy, ...) passes through unchanged.
    for key in data.keys():
        if key not in teacher.keys():
            value = data.get(key)
            if isinstance(value, NonTensorData):
                teacher[key] = value
    return teacher, layout


def teacher_rows_to_student(
    log_probs: torch.Tensor, data: TensorDict, layout: list[tuple[int, int, int, int]]
) -> TensorDict:
    """Map teacher ``log_probs`` (nested over prompt + teacher response) to student rows.

    Returns ``teacher_logprobs`` (float32) and ``teacher_ids`` (int32), each nested with
    per-sample shape ``(prompt_len + response_len, 1)``, the layout of the pool teacher.
    """
    responses = data["responses"].unbind()
    rows = log_probs.unbind()
    out_logprobs, out_ids = [], []
    for row, response, (prompt_len, response_len, teacher_len, skip) in zip(rows, responses, layout, strict=True):
        if row.numel() != prompt_len + teacher_len:
            raise ValueError(f"Teacher returned {row.numel()} log-probs for a {prompt_len + teacher_len}-token input")
        body_len = response_len - skip
        logprobs = torch.zeros(prompt_len + response_len, 1, dtype=torch.float32)
        ids = torch.zeros(prompt_len + response_len, 1, dtype=torch.int32)
        if body_len:
            # Row r scores token r + 1: the body tokens of the student start at prompt_len + skip and
            # those of the teacher at prompt_len + teacher_len - body_len.
            src = slice(prompt_len - 1 + teacher_len - body_len, prompt_len - 1 + teacher_len)
            dst = slice(prompt_len - 1 + skip, prompt_len - 1 + response_len)
            logprobs[dst, 0] = row[src].float().cpu()
            ids[dst, 0] = response[skip:].to(torch.int32).cpu()
        out_logprobs.append(logprobs)
        out_ids.append(ids)
    return TensorDict(
        {"teacher_logprobs": _nested(out_logprobs), "teacher_ids": _nested(out_ids)},
        batch_size=[len(layout)],
    )
