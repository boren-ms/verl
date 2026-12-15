"""Verify canonical bucket definitions and display keyword coverage."""

import pytest

from recipe.phimm.tools.voice_code_bench import display_keyword_counts, entity_buckets


@pytest.mark.parametrize(
    "kind,value,expected",
    [
        ("product_code", "SKU-OLV-4832", ["contains_digits", "alnum"]),
        ("phone_number", "212-555-0100", ["contains_digits"]),
        ("command", "--dry-run", []),
        ("url", "https://abc1234.test", ["contains_digits"]),
        ("identifier", "ABC123", ["contains_digits"]),
    ],
)
def test_entity_buckets(kind, value, expected):
    assert entity_buckets({"type": kind, "canonical": value}) == expected


def test_display_keyword_includes_sentence_final_punctuation():
    result = display_keyword_counts("Call 212-555-0100.", "Call 212-555-0100.", ["212-555-0100"])
    assert result == {"kw_nerr": 0, "kw_nref": 1}
    changed = display_keyword_counts("Call 212-555-0100.", "Call 212-555-0101.", ["212-555-0100"])
    assert changed == {"kw_nerr": 1, "kw_nref": 1}
