# Copyright 2026 Bo Ren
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
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_fisher_numbers as B  # noqa: E402


def spans(text):
    res = B.process_text(text)
    return [(s["text"], s["type"]) for s in res["spans"]], [w for w, _ in res["ambiguous"]]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("I worked twenty five hours", [("twenty five hours", "number_unit")]),
        ("it was seven dollars", [("seven dollars", "number_unit")]),
        ("six hundred and fifty of them", [("six hundred and fifty", "multiword")]),
        ("after nine eleven", [("nine eleven", "multiword")]),
        ("in nineteen eighty one", [("nineteen eighty one", "year")]),
        ("back in eighty one", [("eighty one", "year")]),
        ("twenty-five kids", [("twenty-five kids", "number_unit")]),
        ("the 1990s", [("1990s", "arabic")]),
        ("she is thirty", [("thirty", "single")]),
        ("at five p.m.", [("five p.m.", "number_unit")]),
    ],
)
def test_number_spans(text, expected):
    assert spans(text)[0] == expected


@pytest.mark.parametrize(
    "text, ambiguous",
    [
        ("no one knows", ["one"]),
        ("one of them", ["one"]),
        ("the first one", ["first", "one"]),
        ("wait a second", ["second"]),
        ("the one day", ["one"]),
        ("friends one one group", ["one", "one"]),
    ],
)
def test_ambiguous_words_are_not_hits(text, ambiguous):
    found, amb = spans(text)
    assert found == []
    assert amb == ambiguous


def test_one_counts_with_unit_or_inside_number():
    assert spans("one dollar")[0] == [("one dollar", "number_unit")]
    assert spans("twenty one")[0] == [("twenty one", "multiword")]
    assert spans("one to three calls")[0] == [("one", "single"), ("three", "single")]


@pytest.mark.parametrize(
    "text, written",
    [
        ("I worked twenty five hours.", "I worked 25 hours."),
        ("It was eight dollars, uh, six hundred and fifty of them.", "It was $8, uh, 650 of them."),
        ("fifteen percent", "15%"),
        ("In nineteen eighty one we moved, back in eighty one.", "In 1981 we moved, back in 81."),
        ("two thousand five", "2005"),
        ("ten thousand dollars a year", "$10,000 a year"),
        ("two million dollars", "$2 million"),
        ("twenty first century", "21st century"),
        ("the eighties", "the 80s"),
        ("at five p.m.", "at 5 p.m."),
        ("two point five", "2.5"),
    ],
)
def test_text_written(text, written):
    res = B.process_text(text)
    assert res["written"] == written
    assert res["status"] == "changed"


@pytest.mark.parametrize(
    "text",
    [
        "a million dollars",  # "a" is not rewritten to "1"
        "three thirty",  # clock time would need an added colon the normalizer rejects
        "nine eleven",
        "no one knows",
        "a third of it",
        "fifteen, sixteen years",  # normalizer joins comma-separated numbers
        "two and a half years",
    ],
)
def test_text_written_kept_spoken(text):
    assert B.process_text(text)["written"] == text


def test_check_rejects_symbol_without_spoken_unit():
    text = "six hundred and fifty"
    sp, _ = B.classify_spans(text)
    assert "symbol_without_unit:$" in B.check_row(text, "$650", sp, {0: "$650"})
    assert "new_apostrophe" in B.check_row("eighty one", "'81", *_one("eighty one", "'81"))
    assert B.check_row(text, "650", sp, {0: "650"}) == []


def _one(text, new):
    sp, _ = B.classify_spans(text)
    return sp, {0: new}
