"""ASR OPD format-header helpers: header split, BPE header/body tokens and the teacher prefix."""

import pytest
from omegaconf import OmegaConf

from recipe.phimm.agentic.distill import (
    NATIVE_TEACHER_PREFIX,
    format_header_split,
    mask_format_tokens,
    teacher_prefix_ids,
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


@pytest.mark.parametrize("leftover", ["", "In"])
def test_teacher_prefix_is_native_header_and_reencoded_leftover(leftover):
    tok = _CharTokenizer()
    assert teacher_prefix_ids(tok, leftover) == tok.encode(NATIVE_TEACHER_PREFIX) + tok.encode(leftover)
