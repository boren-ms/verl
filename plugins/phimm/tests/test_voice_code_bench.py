# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
