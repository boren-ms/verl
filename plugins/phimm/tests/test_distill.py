"""ASR OPD format-header helpers: header split, BPE header/body tokens and the native teacher prefix."""

import pytest
from omegaconf import OmegaConf

from recipe.phimm.agentic.distill import (
    NATIVE_TEACHER_PREFIX,
    format_header_split,
    mask_format_tokens,
    native_teacher_response,
)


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
def test_format_header_split_counts_only_header_tokens(text, header):
    tok = _CharTokenizer()
    assert format_header_split(tok, tok.encode(text))[0] == len(header)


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


@pytest.mark.parametrize(
    "config,expected",
    [
        ({}, False),
        ({"opd": None}, False),
        ({"opd": {"mask_format_tokens": False}}, False),
        ({"opd": {"mask_format_tokens": True}}, True),
    ],
)
def test_mask_format_tokens_defaults_to_pre_opd_behavior(config, expected):
    assert mask_format_tokens(OmegaConf.create(config)) is expected


@pytest.mark.parametrize("format_len,leftover", [(0, ""), (2, ""), (2, "In")])
def test_native_teacher_response_replaces_student_header(format_len, leftover):
    tok = _CharTokenizer()
    response = [60, 61, 40, 41]
    extra_fields = {"asr_format_len": format_len, "asr_format_leftover": leftover}
    teacher_response, skip = native_teacher_response(tok, extra_fields, response)
    assert skip == format_len
    assert teacher_response == tok.encode(NATIVE_TEACHER_PREFIX) + tok.encode(leftover) + response[format_len:]
