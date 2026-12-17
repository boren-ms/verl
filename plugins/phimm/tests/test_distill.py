"""ASR distillation helpers: teacher-row realignment and teacher-forced targets."""

import pytest
import torch

from recipe.phimm.agentic.distill import align_teacher_rows, teacher_forced_response_ids


def _rows(length, k, offset):
    ids = torch.arange(length * k, dtype=torch.int32).reshape(length, k) + offset
    return ids, -ids.float() / 100


@pytest.mark.parametrize("teacher_prompt_len,student_prompt_len", [(5, 9), (9, 9), (12, 4)])
@pytest.mark.parametrize("k", [1, 4])
def test_rows_predicting_response_tokens_are_realigned(teacher_prompt_len, student_prompt_len, k):
    response_len = 3
    teacher_ids, teacher_logprobs = _rows(teacher_prompt_len + response_len, k, offset=1)
    ids, logprobs = align_teacher_rows(teacher_ids, teacher_logprobs, student_prompt_len, response_len)
    assert ids.shape == logprobs.shape == (student_prompt_len + response_len, k)
    # Response token j is predicted by row P - 1 + j in both sequences (the slice
    # no_padding_2_padding extracts as [seq_end - R - 1, seq_end - 1)).
    for j in range(response_len):
        assert torch.equal(ids[student_prompt_len - 1 + j], teacher_ids[teacher_prompt_len - 1 + j])
        assert torch.equal(logprobs[student_prompt_len - 1 + j], teacher_logprobs[teacher_prompt_len - 1 + j])
    # Every other row is zero (masked out by response_mask), including the dummy last row.
    keep = torch.zeros(student_prompt_len + response_len, dtype=torch.bool)
    keep[student_prompt_len - 1 : student_prompt_len - 1 + response_len] = True
    assert not ids[~keep].any() and not logprobs[~keep].any()
    total = student_prompt_len + response_len
    seq_end = total
    assert torch.equal(ids[seq_end - response_len - 1 : seq_end - 1], teacher_ids[-response_len - 1 : -1])


def test_rejects_too_few_teacher_rows():
    ids, logprobs = _rows(3, 2, offset=0)
    with pytest.raises(ValueError):
        align_teacher_rows(ids, logprobs, student_prompt_len=4, response_len=3)
    with pytest.raises(ValueError):
        align_teacher_rows(ids, logprobs[:, :1], student_prompt_len=4, response_len=1)


class _Chat:
    def apply_chat_template(self, messages, add_generation_prompt, tokenize, **kwargs):
        text = "".join(f"<s>{m['role']}:{m['content']}</s>" for m in messages)
        if add_generation_prompt:
            return text + "<s>assistant:"
        return text[: -len("</s>")] + "</s>\n" if messages[-1]["role"] == "assistant" else text


class _Tokenizer:
    eos_token_id = 1

    def encode(self, text, add_special_tokens=False):
        ids = []
        for part in text.replace("</s>", "\0").split("\0"):
            ids.extend(ord(c) for c in part)
            ids.append(self.eos_token_id)
        return ids[:-1]


def test_teacher_forced_target_stops_at_first_end_of_turn():
    messages = [{"role": "user", "content": "task"}]
    target = "<src=English><tgt=English>\n<verb>\nhello"
    response = teacher_forced_response_ids(_Tokenizer(), _Chat(), messages, target)
    # Assistant suffix is "target</s>\n": keep through </s>, drop the trailing newline.
    assert response == [*(ord(c) for c in target), 1]


@pytest.mark.parametrize("target", ["", None])
def test_teacher_forced_target_must_be_nonempty(target):
    with pytest.raises(ValueError):
        teacher_forced_response_ids(_Tokenizer(), _Chat(), [{"role": "user", "content": "x"}], target)


def test_teacher_forced_target_rejects_template_that_rewrites_prompt():
    class Rewriting(_Chat):
        def apply_chat_template(self, messages, add_generation_prompt, tokenize, **kwargs):
            text = super().apply_chat_template(messages, add_generation_prompt, tokenize, **kwargs)
            return text if add_generation_prompt else "changed" + text

    with pytest.raises(ValueError, match="Chat template"):
        teacher_forced_response_ids(_Tokenizer(), Rewriting(), [{"role": "user", "content": "x"}], "y")
