"""Check the optional header mask against historical RL v2 semantics."""

import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

HELPERS = runpy.run_path(str(Path(__file__).parents[1] / "src/recipe/phimm/agentic/format_mask.py"))


def tokenizer_for(pieces):
    tokenizer = Mock()
    tokenizer.decode.side_effect = lambda token_ids, **kwargs: "".join(pieces[index] for index in token_ids)
    return tokenizer


@pytest.mark.parametrize("validate,enabled", [(False, False), (True, False), (True, True)])
def test_default_and_validation_never_decode_or_mask(validate, enabled):
    tokenizer = Mock()
    config = {"opd": {"mask_format_tokens": enabled}}
    assert HELPERS["training_response_mask"](config, tokenizer, [0, 1], validate=validate) == ([1, 1], {})
    tokenizer.decode.assert_not_called()


@pytest.mark.parametrize(
    "pieces,expected_mask,leftover",
    [
        (["<VERBATIM>", "\n", "Hello"], [0, 0, 1], ""),
        (["<VERBAT", "IM>In", "coming"], [0, 0, 1], "In"),
        (["<src=English><tgt=English>\n", "<READABLE>\n", "Hello"], [0, 0, 1], ""),
        (["<LEXICAL>\n", "Hello"], [0, 1], ""),
        (["plain", " text"], [1, 1], ""),
        (["<VERBA", "TIM"], [1, 1], ""),
        (["<VERBATIM>"], [0], ""),
    ],
)
def test_header_boundaries_match_rl_v2(pieces, expected_mask, leftover):
    config = SimpleNamespace(opd={"mask_format_tokens": True})
    response_mask, fields = HELPERS["training_response_mask"](
        config, tokenizer_for(pieces), list(range(len(pieces))), validate=False
    )
    assert response_mask == expected_mask
    assert fields == {"asr_format_len": expected_mask.count(0), "asr_format_leftover": leftover}


def test_header_scan_limit_and_custom_pattern():
    tokenizer = tokenizer_for(["<" + "x" * 63, ">", "body"])
    assert HELPERS["format_header_split"](tokenizer, [0, 1, 2], r"<x+>") == (2, "")
    tokenizer = tokenizer_for(["x"] * 64 + ["<VERBATIM>"])
    assert HELPERS["format_header_split"](tokenizer, list(range(65))) == (0, "")
    assert tokenizer.decode.call_count == 64


def test_absent_options_preserve_default_behavior():
    tokenizer = Mock()
    assert HELPERS["training_response_mask"]({}, tokenizer, [], validate=False) == ([], {})
    tokenizer.decode.assert_not_called()
