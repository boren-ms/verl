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

import re

import torch

# Teacher-native format header of the 2609 ASR output (see recipe.phimm.data.prompts).
NATIVE_TEACHER_PREFIX = "<src=English><tgt=English>\n<VERBATIM>\n"
# A leading output header: optional language tags, then one style tag, then an optional newline.
DEFAULT_FORMAT_HEADER_REGEX = r"(?:<src=[^>\n]+><tgt=[^>\n]+>[^\S\n]*\n)?<(?:VERBATIM|READABLE|LEXICAL)>\n?"
_MAX_FORMAT_TOKENS = 64


def opd_options(config) -> dict:
    """Read the ``opd`` switches; absent keys keep the pre-OPD behavior.

    ``teacher_prefix``: ``student`` scores the student's own response as is;
    ``native`` replaces the student's format header with ``native_prefix`` before
    teacher scoring. ``mask_format_tokens`` zeroes the header in ``response_mask``
    so neither the OPD nor the RL loss trains on format tokens.
    """
    if config is None:
        opd = None
    else:
        opd = config.get("opd", None) if hasattr(config, "get") else getattr(config, "opd", None)
    opd = dict(opd or {})
    options = {
        "teacher_prefix": opd.get("teacher_prefix", "student"),
        "mask_format_tokens": bool(opd.get("mask_format_tokens", False)),
        "native_prefix": opd.get("native_prefix", NATIVE_TEACHER_PREFIX),
        "format_header_regex": opd.get("format_header_regex", DEFAULT_FORMAT_HEADER_REGEX),
    }
    if options["teacher_prefix"] not in ("student", "native"):
        raise ValueError(f"opd.teacher_prefix must be 'student' or 'native'; got {options['teacher_prefix']!r}")
    if options["teacher_prefix"] == "native" and not options["native_prefix"]:
        raise ValueError("opd.teacher_prefix=native requires a nonempty opd.native_prefix")
    if options["teacher_prefix"] == "native" and not options["mask_format_tokens"]:
        # The student's header tokens have no teacher row under a replaced prefix.
        raise ValueError("opd.teacher_prefix=native requires opd.mask_format_tokens=true")
    return options


def format_header_split(tokenizer, response_ids, header_regex=DEFAULT_FORMAT_HEADER_REGEX) -> tuple[int, str]:
    """Split a response into its leading format header tokens and the body.

    Returns ``(format_len, leftover)``: the first ``format_len`` response tokens carry the
    header (at most 64 tokens) and ``leftover`` is the body text that the last of them also
    carries. BPE often merges the header's closing ``>`` with the first body characters
    (``<VERBATIM>In`` -> ``... 'IM', '>In'``); that token belongs to the header span, so it is
    masked from the loss, and its body part (``"In"``) is returned for the teacher's prompt.
    Returns ``(0, "")`` when the response does not start with a header.
    """
    pattern = re.compile(header_regex)
    best = (0, "", 0)  # (tokens, leftover, matched header chars)
    for k in range(1, min(len(response_ids), _MAX_FORMAT_TOKENS) + 1):
        text = tokenizer.decode(list(response_ids[:k]), skip_special_tokens=False)
        match = pattern.match(text)
        if match is None:
            continue
        if match.end() == len(text):
            best = (k, "", match.end())  # the header ends exactly at a token boundary
            continue
        # This token runs past the header: it straddles header and body, unless a shorter
        # prefix already matched the whole header.
        if match.end() > best[2]:
            best = (k, text[match.end() :], match.end())
        break
    return best[0], best[1]


def format_header_len(tokenizer, response_ids, header_regex=DEFAULT_FORMAT_HEADER_REGEX) -> int:
    """Number of leading response tokens that carry the format header (see ``format_header_split``)."""
    return format_header_split(tokenizer, response_ids, header_regex)[0]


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


def align_native_teacher_rows(
    teacher_ids: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    student_prompt_len: int,
    format_len: int,
    response_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align teacher rows scored on ``prompt + native_prefix + body`` to the student.

    The student's response is ``header (format_len tokens) + body``; the teacher saw
    the same body after its native header. Only body positions get teacher rows; the
    header rows stay zero and are masked out by ``response_mask``.
    """
    body_len = response_len - format_len
    if format_len < 0 or body_len < 0:
        raise ValueError(f"Invalid lengths: {format_len=}, {response_len=}")
    if body_len == 0:
        total = student_prompt_len + response_len
        return (
            teacher_ids.new_zeros((total, teacher_ids.shape[1])),
            teacher_logprobs.new_zeros((total, teacher_logprobs.shape[1])),
        )
    return align_teacher_rows(
        teacher_ids, teacher_logprobs, student_prompt_len=student_prompt_len + format_len, response_len=body_len
    )
