"""ASR distillation helpers: teacher-row realignment and teacher-forced targets."""

import pytest
import torch

from recipe.phimm.agentic.distill import (
    DEFAULT_FORMAT_HEADER_REGEX,
    NATIVE_TEACHER_PREFIX,
    align_native_teacher_rows,
    align_teacher_rows,
    format_header_len,
    format_header_split,
    opd_options,
    teacher_forced_response_ids,
)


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


class _CharTokenizer:
    """One token per character; decoding joins them back."""

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(i) for i in ids)


@pytest.mark.parametrize(
    "text,header",
    [
        ("<VERBATIM>hello", "<VERBATIM>"),
        ("<VERBATIM>\nhello", "<VERBATIM>\n"),
        ("<src=English><tgt=English>\n<VERBATIM>\nhello", "<src=English><tgt=English>\n<VERBATIM>\n"),
        ("hello <VERBATIM>", ""),
        ("<VERBATIM", ""),
        ("<VERBATIM>", "<VERBATIM>"),
    ],
)
def test_format_header_len_counts_only_header_tokens(text, header):
    tok = _CharTokenizer()
    assert format_header_len(tok, tok.encode(text)) == len(header)


class _PieceTokenizer:
    def __init__(self, pieces):
        self.pieces = pieces

    def decode(self, ids, **kwargs):
        return "".join(self.pieces[i] for i in ids)


@pytest.mark.parametrize(
    "pieces,ids,expected",
    [
        # Qwen BPE merges the closing '>' with the first body characters: '<','VER','BAT','IM','>In'.
        ({1: "<", 2: "VER", 3: "BAT", 4: "IM", 5: ">In", 6: " the"}, [1, 2, 3, 4, 5, 6], (5, "In")),
        ({1: "<", 2: "VER", 3: "BAT", 4: "IM", 5: ">", 6: "Okay"}, [1, 2, 3, 4, 5, 6], (5, "")),
        # The header ends at a token boundary and the next token starts with a newline + body.
        ({1: "<VERBATIM>", 2: "\nIn", 3: " x"}, [1, 2, 3], (2, "In")),
        ({1: "<VERBATIM>\n", 2: "In"}, [1, 2], (1, "")),
        ({1: "In", 2: " the"}, [1, 2], (0, "")),
        ({1: "<VERBATIM"}, [1], (0, "")),
    ],
)
def test_format_header_split_masks_tokens_straddling_header_and_body(pieces, ids, expected):
    assert format_header_split(_PieceTokenizer(pieces), ids) == expected
    assert format_header_len(_PieceTokenizer(pieces), ids) == expected[0]


def test_opd_options_default_keeps_pre_opd_behavior():
    assert opd_options(None) == {
        "teacher_prefix": "student",
        "mask_format_tokens": False,
        "native_prefix": NATIVE_TEACHER_PREFIX,
        "format_header_regex": DEFAULT_FORMAT_HEADER_REGEX,
    }
    assert opd_options({"opd": {"teacher_prefix": "native", "mask_format_tokens": True}})["teacher_prefix"] == "native"


@pytest.mark.parametrize(
    "opd,match",
    [
        ({"teacher_prefix": "other"}, "student' or 'native"),
        ({"teacher_prefix": "native", "mask_format_tokens": False}, "mask_format_tokens=true"),
        ({"teacher_prefix": "native", "mask_format_tokens": True, "native_prefix": ""}, "nonempty"),
    ],
)
def test_opd_options_rejects_invalid(opd, match):
    with pytest.raises(ValueError, match=match):
        opd_options({"opd": opd})


@pytest.mark.parametrize("format_len", [0, 1, 3])
def test_native_rows_cover_only_body_positions(format_len):
    student_prompt_len, response_len, native_len, k = 7, 6, 4, 2
    body_len = response_len - format_len
    teacher_prompt_len = 3 + native_len  # unexpanded prompt + native header
    ids, logprobs = _rows(teacher_prompt_len + body_len, k, offset=1)
    out_ids, out_lp = align_native_teacher_rows(
        ids, logprobs, student_prompt_len=student_prompt_len, format_len=format_len, response_len=response_len
    )
    assert out_ids.shape == (student_prompt_len + response_len, k)
    body_start = student_prompt_len + format_len
    for j in range(body_len):
        assert out_ids[body_start - 1 + j].tolist() == ids[teacher_prompt_len - 1 + j].tolist()
        assert out_lp[body_start - 1 + j].tolist() == logprobs[teacher_prompt_len - 1 + j].tolist()
    # Rows predicting prompt or header tokens stay zero.
    assert not out_ids[: body_start - 1].any()


def test_native_rows_for_header_only_response_are_zero():
    ids, logprobs = _rows(8, 1, offset=1)
    out_ids, out_lp = align_native_teacher_rows(ids, logprobs, student_prompt_len=5, format_len=3, response_len=3)
    assert out_ids.shape == (8, 1) and not out_ids.any() and not out_lp.any()


def _nested(tensors):
    return torch.nested.as_nested_tensor(tensors, layout=torch.jagged)


COLOCATED_SAMPLES = [
    # prompt (HF-expanded), student response (header + body), teacher response (native + body), skip
    ([1, 2, 3, 4, 5], [60, 61, 40, 41, 101], [7, 8, 9, 40, 41, 101], 2),
    ([1, 2, 3], [62, 42, 101], [7, 8, 9, 5, 42, 101], 1),  # straddling token: leftover [5] re-encoded
    ([1, 2, 3, 4], [43, 44], [43, 44], 0),  # student prefix: teacher scores the response as is
    ([1, 2], [63], [7, 8, 9], 1),  # header-only response: nothing scored
]


def _student_batch(samples):
    from tensordict import TensorDict

    return TensorDict(
        {
            "prompts": _nested([torch.tensor(p) for p, _, _, _ in samples]),
            "responses": _nested([torch.tensor(r) for _, r, _, _ in samples]),
            "position_ids": _nested([torch.arange(len(p) + len(r)) for p, r, _, _ in samples]),
            "teacher_responses": _nested([torch.tensor(t) for _, _, t, _ in samples]),
            "teacher_response_skip": torch.tensor([s for _, _, _, s in samples]),
        },
        batch_size=[len(samples)],
    )


def test_colocated_rows_match_pool_teacher_rows():
    """Pool (vLLM) and colocated teachers scoring the same body tokens give identical student rows."""
    from verl.trainer.distillation.colocated import build_teacher_batch, teacher_rows_to_student

    data = _student_batch(COLOCATED_SAMPLES)
    _, layout = build_teacher_batch(data)
    inference_prompt_len = 3  # vLLM sees the unexpanded audio marker: a different prompt length

    def score(token, j):  # the teacher's log-prob of the j-th scored body token
        return -0.01 * token - 0.1 * j

    engine_rows, expected = [], []
    for prompt, response, teacher_response, skip in COLOCATED_SAMPLES:
        body = response[skip:]
        # Engine output over prompt + teacher response: row t scores token t + 1; other rows are noise.
        rows = torch.full((len(prompt) + len(teacher_response),), -123.0)
        start = len(prompt) - 1 + len(teacher_response) - len(body)
        for j, token in enumerate(body):
            rows[start + j] = score(token, j)
        engine_rows.append(rows)
        # vLLM prompt_logprobs over inference prompt + teacher response, aligned as the pool teacher.
        pool_len = inference_prompt_len + len(teacher_response)
        pool_lp = torch.full((pool_len, 1), -456.0)
        pool_ids = torch.zeros((pool_len, 1), dtype=torch.int32)
        pool_start = inference_prompt_len - 1 + len(teacher_response) - len(body)
        for j, token in enumerate(body):
            pool_lp[pool_start + j, 0] = score(token, j)
            pool_ids[pool_start + j, 0] = token
        expected.append(
            align_native_teacher_rows(
                pool_ids, pool_lp, student_prompt_len=len(prompt), format_len=skip, response_len=len(response)
            )
        )

    out = teacher_rows_to_student(_nested(engine_rows), data, layout)
    for i, (ids, logprobs) in enumerate(expected):
        assert out["teacher_logprobs"][i].dtype == torch.float32
        assert out["teacher_ids"][i].dtype == torch.int32
        assert torch.equal(out["teacher_logprobs"][i], logprobs)
        assert torch.equal(out["teacher_ids"][i], ids)
