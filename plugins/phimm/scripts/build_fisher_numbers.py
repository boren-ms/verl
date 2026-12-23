#!/usr/bin/env python3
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
"""Build the Fisher "numbers" subset: rows whose reference text contains numbers.

Fisher references spell numbers as English words ("twenty five hours",
"seven dollars", "nineteen eighty one").  This script scans the ``text`` field of
each input JSONL, marks number spans with a deterministic rule set, and writes
only the hit rows, unchanged except for three added fields:

* ``number_spans``: list of ``{"text", "start", "end", "type"}`` (character
  offsets into ``text``).  ``type`` is one of ``arabic``, ``number_unit``,
  ``year``, ``multiword`` or ``single``.  Ambiguous single ``one`` / ``first`` /
  ``second`` are not number spans; they are only counted in the summary.
* ``text_written``: ``text`` with the number spans rewritten in written style
  (``twenty five hours`` -> ``25 hours``, ``eight dollars`` -> ``$8``).  Only
  spoken number words are replaced; no unit, symbol, century or apostrophe the
  speaker did not say is added.  Everything outside the spans is kept verbatim.
* ``text_written_status``: ``changed``, ``unchanged`` or
  ``fallback_failed_check``.  A row failing any check keeps ``text_written ==
  text``; its reasons go to ``text_written_failures.jsonl``.

Row checks for ``text_written``:

1. Text outside ``number_spans`` is byte-identical, in order.
2. ``EnglishTextNormalizer`` from ``utils/open_asr_normalizer/upstream`` maps
   ``text`` and ``text_written`` to the same string.
3. Every ``$ % ¢ € £`` in a rewritten span matches a unit word spoken in the
   same span (dollar(s), percent, cent(s), euro(s), pound(s)).
4. A rewritten span has no new apostrophe and no letters other than words of the
   original span and ordinal suffixes (st/nd/rd/th).

Matching rules (see ``classify_spans``):

* ``arabic``: any run containing an ASCII digit.
* Number words: zero..nineteen, twenty..ninety, hundred/thousand/million/
  billion/trillion, ordinals (third, twentieth, hundredth, ...), decades
  (twenties..nineties), plural scales (hundreds, thousands, ...).  Hyphenated
  words are split (``twenty-five``).  Adjacent number words join into one span
  only when the pair is valid inside a number (``twenty`` + ``five``,
  ``five`` + ``hundred``, ``hundred`` [and] ``fifty``, ``nineteen`` [oh]
  ``eighty``, cardinal [point] cardinal, ``a`` + scale); spans never cross
  punctuation other than hyphens, and nothing joins after an ordinal, so
  ``the first one`` stays two ambiguous words.
* Span type priority: ``number_unit`` (followed by a unit word, optionally after
  one modifier like ``more``; or by ``a``/``an``/``per`` + time unit) > ``year``
  > ``multiword`` (two or more number words) > ``single``.
* Ambiguous words: a span that is exactly ``one``, ``first`` or ``second`` is
  ambiguous ("no one", "one of them", "at first", "a second").  ``one`` becomes
  ``number_unit`` when followed by a unit word, unless the unit is day/night or
  ``one`` follows a determiner (the/this/that/no/any/every/each/which/some/
  another/a/an).  ``first`` / ``second`` are always ambiguous when single;
  inside a larger number (``twenty first``, ``one second``) they count.

Usage (remote node; inputs/outputs may be ``az://`` with blobfile installed)::

    python build_fisher_numbers.py \
        --input fisher_org=fisher_org.jsonl --input fisher_sc23=fisher_sc23.jsonl \
        --out-dir out --workers 8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine".split())}
TEENS = {
    w: i + 10
    for i, w in enumerate("ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())
}
TENS = {w: (i + 2) * 10 for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
SCALES = {
    "hundred": 100,
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
    "trillion": 1_000_000_000_000,
}
ORD_UNITS = {w: i + 1 for i, w in enumerate("first second third fourth fifth sixth seventh eighth ninth".split())}
ORD_OTHER = {
    **{
        w: i + 10
        for i, w in enumerate(
            "tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth".split()
        )
    },
    **{
        w: (i + 2) * 10
        for i, w in enumerate("twentieth thirtieth fortieth fiftieth sixtieth seventieth eightieth ninetieth".split())
    },
    "hundredth": 100,
    "thousandth": 1_000,
    "millionth": 1_000_000,
}
DECADES = {
    w: (i + 2) * 10
    for i, w in enumerate("twenties thirties forties fifties sixties seventies eighties nineties".split())
}
SCALE_PLURALS = {"hundreds", "thousands", "millions", "billions", "trillions"}
AMBIGUOUS = {"one", "first", "second"}
DETERMINERS = {"the", "this", "that", "no", "any", "every", "each", "which", "some", "another", "a", "an"}
RANGE_WORDS = {"to", "through", "or", "and"}
YEAR_PREPS = {"in", "since", "until", "till", "til", "from", "year"}

UNIT_WORDS = set(
    """
    dollar dollars buck bucks cent cents penny pennies grand k percent euro euros pound pounds
    year years month months week weeks day days hour hours minute minutes second seconds o'clock
    mile miles foot feet inch inches yard yards acre acres meter meters kilometer kilometers kilo kilos
    ounce ounces gallon gallons degree degrees lbs mph
    times people kids children girls boys sons daughters brothers sisters grandchildren grandkids students
    members cats dogs points credits channels cars houses states countries games books movies episodes
    classes grade grades jobs employees rooms bedrooms bathrooms floors stories pages calories percentile
    """.split()
)
TIME_UNITS = {"day", "week", "month", "year", "hour", "night", "minute"}
UNIT_MODIFIERS = {
    "more",
    "other",
    "extra",
    "whole",
    "full",
    "straight",
    "additional",
    "different",
    "solid",
    "long",
    "short",
}
ONE_BAD_UNITS = {"day", "days", "night", "time", "times", "point", "second"}
SYMBOL_UNITS = {
    "$": {"dollar", "dollars"},
    "%": {"percent"},
    "¢": {"cent", "cents"},
    "€": {"euro", "euros"},
    "£": {"pound", "pounds"},
}

TOKEN_RE = re.compile(
    r"(?P<num>[$£€]?\d[\d,.:/]*(?:%|st|nd|rd|th|s|k|K)?)|(?P<word>[A-Za-z]+(?:'[A-Za-z]+)*)|(?P<hy>-)|(?P<punct>[^\sA-Za-z\d-])"
)
AMPM_RE = re.compile(r"\s*(?:[ap]\.\s?m\.?|[ap] m\b|pm\b)", re.I)


def kind(word: str) -> str | None:
    w = word.lower()
    if w in UNITS:
        return "unit"
    if w in TEENS:
        return "teen"
    if w in TENS:
        return "tens"
    if w in SCALES:
        return "scale"
    if w in ORD_UNITS:
        return "ord_unit"
    if w in ORD_OTHER:
        return "ord_other"
    if w in DECADES:
        return "decade"
    if w in SCALE_PLURALS:
        return "scale_pl"
    return None


CARDINAL = {"unit", "teen", "tens", "scale"}
SMALL = {"unit", "teen", "tens"}


def can_join(a: str, b: str) -> bool:
    """Whether number word kind ``b`` may directly follow kind ``a`` in one span."""
    if a in {"ord_unit", "ord_other", "decade", "scale_pl"}:
        return False
    if a == "tens" and b in {"unit", "ord_unit"}:
        return True
    if a in SMALL and b == "scale":
        return True
    if a == "scale" and b in CARDINAL | {"ord_unit", "ord_other"}:
        return True
    if a in SMALL and b in SMALL:  # years, digit sequences, "nine eleven"
        return True
    if a in {"teen", "tens"} and b == "decade":  # nineteen eighties
        return True
    if a == "teen" and b == "ord_other":
        return False
    return False


# ---------------------------------------------------------------------------
# Tokenization and span detection
# ---------------------------------------------------------------------------


def tokenize(text: str) -> list[dict]:
    """Word/number tokens; ``brk`` marks punctuation between this token and the previous one."""
    tokens = []
    brk = True
    for m in TOKEN_RE.finditer(text):
        if m.lastgroup == "punct":
            # apostrophe inside a word is handled by the word regex; any other punctuation breaks
            brk = True
            continue
        if m.lastgroup == "hy":
            continue
        tokens.append(
            {
                "t": m.group(),
                "lw": m.group().lower(),
                "s": m.start(),
                "e": m.end(),
                "num": m.lastgroup == "num",
                "brk": brk,
            }
        )
        brk = False
    for tok in tokens:
        tok["k"] = None if tok["num"] else kind(tok["lw"])
    return tokens


def _unit_after(tokens, j):
    """Return index of the unit token ending a number_unit span starting after index j, else None."""
    n = len(tokens)
    if j + 1 < n and not tokens[j + 1]["brk"]:
        nxt = tokens[j + 1]["lw"]
        if nxt in UNIT_WORDS:
            return j + 1
        if nxt in UNIT_MODIFIERS and j + 2 < n and not tokens[j + 2]["brk"] and tokens[j + 2]["lw"] in UNIT_WORDS:
            return j + 2
        if nxt in {"a", "an", "per"} and j + 2 < n and not tokens[j + 2]["brk"] and tokens[j + 2]["lw"] in TIME_UNITS:
            return j + 2
        if nxt == "per" and j + 2 < n and not tokens[j + 2]["brk"] and tokens[j + 2]["lw"] == "cent":
            return j + 2
    return None


def _range_partner(tokens, j):
    """True when token j is followed by to/through/or/and + a non-ambiguous number word ("one to three")."""
    n = len(tokens)
    if j + 2 < n and not tokens[j + 1]["brk"] and not tokens[j + 2]["brk"] and tokens[j + 1]["lw"] in RANGE_WORDS:
        nxt = tokens[j + 2]
        return nxt["k"] in SMALL and nxt["lw"] not in AMBIGUOUS
    return False


def classify_spans(text: str):
    """Return (spans, ambiguous) for ``text``.

    ``spans``: list of dicts with ``text,start,end,type`` plus private keys
    (``_tok``: number-word tokens, ``_unit``: unit token or None).
    ``ambiguous``: list of ``(word, start)`` for ambiguous single words.
    """
    tokens = tokenize(text)
    spans, ambiguous = [], []
    i, n = 0, len(tokens)
    while i < n:
        tok = tokens[i]
        if tok["num"]:
            j = i
            while j + 1 < n and tokens[j + 1]["num"] and not tokens[j + 1]["brk"]:
                j += 1
            spans.append(
                {
                    "text": text[tok["s"] : tokens[j]["e"]],
                    "start": tok["s"],
                    "end": tokens[j]["e"],
                    "type": "arabic",
                    "_tok": tokens[i : j + 1],
                    "_unit": None,
                }
            )
            i = j + 1
            continue
        start = i
        lead_a = False
        if tok["lw"] in {"a", "an"} and i + 1 < n and not tokens[i + 1]["brk"] and tokens[i + 1]["k"] == "scale":
            lead_a = True
            i += 1
            tok = tokens[i]
        if tok["k"] is None:
            i += 1
            continue
        words = [tok]
        j = i
        while j + 1 < n:
            nxt = tokens[j + 1]
            if nxt["brk"]:
                break
            last = words[-1]["k"]
            if nxt["k"] is not None and can_join(last, nxt["k"]):
                words.append(nxt)
                j += 1
                continue
            # connectors: "and" after a scale, "oh" between small numbers, "point" between cardinals
            if j + 2 < n and not tokens[j + 2]["brk"] and tokens[j + 2]["k"] is not None:
                conn, after = nxt["lw"], tokens[j + 2]["k"]
                if (
                    (conn == "and" and last == "scale" and after in SMALL | {"ord_unit", "ord_other"})
                    or (conn in {"oh", "o"} and last in SMALL and after == "unit" and tokens[j + 2]["lw"] != "zero")
                    or (conn == "point" and last in CARDINAL and after in SMALL)
                ):
                    words.append(nxt)  # keep connector as a word with k=None marker
                    words[-1] = {**nxt, "k": "conn"}
                    words.append(tokens[j + 2])
                    j += 2
                    continue
            break
        num_words = [w for w in words if w["k"] != "conn"]
        span_start = tokens[start]["s"]
        unit_idx = _unit_after(tokens, j)
        lw = [w["lw"] for w in num_words]
        prev = tokens[start - 1]["lw"] if start > 0 and not tokens[start]["brk"] else None
        range_one = False
        if len(num_words) == 1 and not lead_a and lw[0] in AMBIGUOUS:
            unit_ok = (
                unit_idx is not None
                and lw[0] == "one"
                and tokens[unit_idx]["lw"] not in ONE_BAD_UNITS
                and prev not in DETERMINERS
            )
            range_one = unit_idx is None and lw[0] == "one" and prev not in DETERMINERS and _range_partner(tokens, j)
            if not (unit_ok or range_one):
                ambiguous.append((lw[0], tok["s"]))
                i = j + 1
                continue
        elif len(num_words) >= 2 and not lead_a and set(lw) == {"one"}:
            # disfluent repetition "one one group"
            ambiguous.extend((w["lw"], w["s"]) for w in num_words)
            i = j + 1
            continue
        end_tok = tokens[unit_idx] if unit_idx is not None else tokens[j]
        span_end = end_tok["e"]
        ampm = AMPM_RE.match(text, span_end) if unit_idx is None and num_words[-1]["k"] in SMALL else None
        if ampm is not None:
            span_end = ampm.end()
        if unit_idx is not None or ampm is not None:
            stype = "number_unit"
        elif is_year(lw, prev):
            stype = "year"
        elif len(num_words) >= 2:
            stype = "multiword"
        else:
            stype = "single"
        spans.append(
            {
                "text": text[span_start:span_end],
                "start": span_start,
                "end": span_end,
                "type": stype,
                "_tok": words,
                "_lead_a": lead_a,
                "_unit": tokens[unit_idx] if unit_idx is not None else None,
                "_between": tokens[j + 1 : unit_idx] if unit_idx is not None else [],
                "_prev": prev,
                "_range_one": range_one,
            }
        )
        i = (unit_idx if unit_idx is not None else j) + 1
        while i < n and tokens[i]["s"] < span_end:
            i += 1
    return spans, ambiguous


def is_year(lw: list[str], prev: str | None) -> bool:
    if not lw:
        return False
    first = lw[0]
    second = lw[1] if len(lw) > 1 else None
    if first in {"seventeen", "eighteen", "nineteen"} and second is not None:
        return second in TENS or second in TEENS or second in DECADES or second in {"oh", "o", "hundred"}
    if first == "twenty" and second is not None:
        return second in TEENS or second in TENS or second in {"oh", "o"}
    if first == "two" and second == "thousand":
        rest = [w for w in lw[2:] if w != "and"]
        if rest:
            try:
                return parse_cardinal(rest)[0] <= 30
            except ValueError:
                return False
        return prev in YEAR_PREPS
    if prev in YEAR_PREPS and len(lw) == 2 and first in TENS and second in UNITS and second != "zero":
        return True
    return False


# ---------------------------------------------------------------------------
# Written-style rewriting (deterministic inverse text normalization)
# ---------------------------------------------------------------------------


def parse_cardinal(words: list[str]) -> tuple[int, bool]:
    """Parse a well-formed cardinal/ordinal word sequence; returns (value, is_ordinal).

    Raises ValueError for sequences that are not one number (e.g. ``five six``).
    """
    total, current, last, last_big = 0, 0, None, None
    ordinal = False
    for idx, w in enumerate(words):
        if ordinal:
            raise ValueError("word after ordinal")
        if w == "and":
            if last != "scale":
                raise ValueError("bad and")
            continue
        if w in ORD_UNITS or w in ORD_OTHER:
            ordinal = True
            v = ORD_UNITS.get(w) or ORD_OTHER[w]
            if v in (100, 1_000, 1_000_000):
                w_kind = "scale"
            else:
                w_kind = "unit" if v < 10 else ("teen" if v < 20 else "tens")
        elif w in UNITS:
            v, w_kind = UNITS[w], "unit"
        elif w in TEENS:
            v, w_kind = TEENS[w], "teen"
        elif w in TENS:
            v, w_kind = TENS[w], "tens"
        elif w in SCALES:
            v, w_kind = SCALES[w], "scale"
        else:
            raise ValueError(w)
        if w_kind == "unit":
            if last == "tens" or last == "scale" or last is None:
                if v == 0 and last is not None:
                    raise ValueError("zero inside")
                current += v
            else:
                raise ValueError("unit after " + str(last))
        elif w_kind in {"teen", "tens"}:
            if last == "scale" or last is None:
                current += v
            else:
                raise ValueError("small after " + str(last))
        else:  # scale
            if v == 100:
                if current == 0 or current >= 100 or last == "scale":
                    raise ValueError("bad hundred")
                current *= 100
            else:
                if current == 0 or (last_big is not None and v >= last_big):
                    raise ValueError("bad scale")
                total += current * v
                current = 0
                last_big = v
        last = w_kind
    if last is None:
        raise ValueError("empty")
    return total + current, ordinal


def ordinal_suffix(v: int) -> str:
    if 10 <= v % 100 <= 20:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(v % 10, "th")


def fmt_int(v: int, year: bool = False) -> str:
    return str(v) if year or v < 1000 else f"{v:,}"


def written_number(lw: list[str], year_ctx: bool) -> str | None:
    """Written form of the number words ``lw`` (lowercase), or None to keep them as spoken."""
    if not lw:
        return None
    # decades: eighties -> 80s, nineteen eighties -> 1980s
    if lw[-1] in DECADES:
        if len(lw) == 1:
            return f"{DECADES[lw[0]]}s"
        if len(lw) == 2 and lw[0] in TEENS:
            return f"{TEENS[lw[0]]}{DECADES[lw[1]]}s"
        return None
    if any(w in SCALE_PLURALS for w in lw):
        return None
    # decimals: two point five -> 2.5
    if "point" in lw:
        k = lw.index("point")
        frac = lw[k + 1 :]
        if not frac or any(w not in UNITS for w in frac):
            return None
        try:
            whole, ordn = parse_cardinal(lw[:k])
        except ValueError:
            return None
        if ordn:
            return None
        return f"{fmt_int(whole)}." + "".join(str(UNITS[w]) for w in frac)
    # years spoken as two pairs: nineteen eighty one, nineteen oh five, twenty ten
    if len(lw) >= 2 and (lw[0] in TEENS or lw[0] == "twenty") and lw[0] != "ten":
        head = TEENS.get(lw[0]) or TENS.get(lw[0])
        rest = lw[1:]
        if (
            lw[0]
            in {"eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"}
            or lw[0] == "twenty"
        ) and rest[0] != "hundred":
            if rest[0] in {"oh", "o"} and len(rest) == 2 and rest[1] in UNITS and rest[1] != "zero":
                if lw[0] in {"seventeen", "eighteen", "nineteen", "twenty"}:
                    return f"{head}0{UNITS[rest[1]]}"
                return None
            try:
                tail, ordn = parse_cardinal(rest)
            except ValueError:
                tail, ordn = None, False
            if tail is not None and not ordn and 10 <= tail <= 99 and (lw[0] != "twenty" or rest[0] not in UNITS):
                if lw[0] in {"seventeen", "eighteen", "nineteen", "twenty"} or year_ctx:
                    return f"{head}{tail:02d}"
                return None
    if "oh" in lw or "o" in lw:
        return None
    if lw == ["nine", "one", "one"]:
        return "911"
    try:
        value, ordn = parse_cardinal(lw)
    except ValueError:
        return None
    if ordn:
        return f"{value}{ordinal_suffix(value)}"
    # 2 million rather than 2,000,000 when the speaker ended on a big scale
    if len(lw) >= 2 and lw[-1] in {"million", "billion", "trillion"} and "and" not in lw:
        try:
            head, _ = parse_cardinal(lw[:-1])
            return f"{fmt_int(head)} {lw[-1]}"
        except ValueError:
            pass
    return fmt_int(value, year=year_ctx)


def rewrite_span(text: str, span: dict) -> str | None:
    """Rewritten text for one span, or None to keep it unchanged."""
    if span["type"] == "arabic" or span.get("_lead_a"):
        return None
    words = span["_tok"]
    lw = [w["lw"] for w in words]
    if len(lw) == 1 and lw[0] in SCALES:  # bare "hundred" / "thousand"
        return None
    if len(lw) == 1 and lw[0] in AMBIGUOUS and not span.get("_range_one"):  # "one" + unit stays spoken
        return None
    if lw[0] == "third" and len(lw) == 1 and span.get("_prev") in {"a", "one", "two"}:
        return None  # fraction
    if len(lw) == 1 and (lw[0] in ORD_OTHER or lw[0] in ORD_UNITS) and span.get("_prev") in {"a"}:
        return None
    num = written_number(lw, year_ctx=span["type"] == "year")
    if num is None:
        return None
    num_start, num_end = words[0]["s"], words[-1]["e"]
    unit = span.get("_unit")
    between = span.get("_between") or []
    if unit is not None and not between:
        u = unit["lw"]
        if u in {"dollar", "dollars"} and not num.endswith(("st", "nd", "rd", "th", "s")):
            return "$" + num
        if u == "percent" and not num.endswith(("st", "nd", "rd", "th", "s")):
            return num + "%"
    return num + text[num_end : span["end"]] if num_start == span["start"] else None


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

_NORMALIZER = None


def normalizer():
    global _NORMALIZER
    if _NORMALIZER is None:
        from recipe.phimm.utils.open_asr_normalizer.upstream.normalizer import EnglishTextNormalizer

        _NORMALIZER = EnglishTextNormalizer()
    return _NORMALIZER


SUFFIX_RE = re.compile(r"\d(st|nd|rd|th|s)\b")


def check_row(text: str, written: str, spans: list[dict], replaced: dict[int, str]) -> list[str]:
    reasons = []
    # 1. outside-span text verbatim, in order (independent regex alignment)
    pattern, pos = [], 0
    for sp in spans:
        pattern.append(re.escape(text[pos : sp["start"]]))
        pattern.append("(.*?)")
        pos = sp["end"]
    pattern.append(re.escape(text[pos:]))
    m = re.fullmatch("".join(pattern), written, re.S)
    if m is None:
        reasons.append("outside_span_changed")
        return reasons
    # 3./4. symbol, apostrophe, letter checks per rewritten span
    for idx, sp in enumerate(spans):
        chunk = replaced.get(idx)
        if chunk is None:
            continue
        orig_words = {w.lower() for w in re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)*", sp["text"])}
        for sym, units in SYMBOL_UNITS.items():
            if sym in chunk and sym not in sp["text"] and not (orig_words & units):
                reasons.append(f"symbol_without_unit:{sym}")
        if chunk.count("'") > sp["text"].count("'"):
            reasons.append("new_apostrophe")
        letters = {w.lower() for w in re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)*", SUFFIX_RE.sub("0", chunk))}
        if letters - orig_words:
            reasons.append("new_letters")
    # 2. normalizer equivalence
    norm = normalizer()
    if norm(text) != norm(written):
        reasons.append("normalizer_mismatch")
    return reasons


# ---------------------------------------------------------------------------
# Row processing
# ---------------------------------------------------------------------------

SPAN_TYPES = ["arabic", "multiword", "number_unit", "year", "single"]


FRACTION_AFTER_RE = re.compile(r"\s+and\s+(?:a\s+)?(?:half|quarter|third)\b", re.I)
PUNCT_GAP_RE = re.compile(r"[\s,.;:!?\-]*")


def span_guard(text: str, sp: dict, new: str, neighbors: list[tuple[int, int]]) -> str | None:
    """Reason to keep a span as spoken even though a rewrite exists, else None.

    The upstream normalizer joins numbers across commas ("fifteen, sixteen" ->
    1516) and reads "two and a half" as 2.5, so rewriting such spans can never
    pass the row check; we keep them spoken instead of failing the whole row.
    """
    if FRACTION_AFTER_RE.match(text, sp["end"]):
        return "followed_by_fraction"
    for s, e in neighbors:
        if e <= sp["start"] and PUNCT_GAP_RE.fullmatch(text, e, sp["start"]):
            return "adjacent_number"
        if s >= sp["end"] and PUNCT_GAP_RE.fullmatch(text, sp["end"], s):
            return "adjacent_number"
    norm = normalizer()
    if norm(sp["text"]) != norm(new):
        return "span_normalizer_mismatch"
    return None


def process_text(text: str) -> dict:
    spans, ambiguous = classify_spans(text or "")
    replaced = {}
    kept = []
    pieces, pos = [], 0
    marks = [(sp["start"], sp["end"]) for sp in spans] + [(st, st + len(w)) for w, st in ambiguous]
    for idx, sp in enumerate(spans):
        new = rewrite_span(text, sp)
        if new is not None and new != sp["text"]:
            why = span_guard(text, sp, new, [m for m in marks if m != (sp["start"], sp["end"])])
            if why is not None:
                kept.append(why)
                new = None
        pieces.append(text[pos : sp["start"]])
        if new is not None and new != sp["text"]:
            replaced[idx] = new
            pieces.append(new)
        else:
            pieces.append(sp["text"])
        pos = sp["end"]
    pieces.append(text[pos:] if text else "")
    written = "".join(pieces) if spans else text
    reasons = []
    if not spans:
        status = None
    elif written == text:
        status = "unchanged"
    else:
        reasons = check_row(text, written, spans, replaced)
        if reasons:
            status, written = "fallback_failed_check", text
        else:
            status = "changed"
    public = [{k: v for k, v in sp.items() if not k.startswith("_")} for sp in spans]
    return {
        "spans": public,
        "ambiguous": ambiguous,
        "written": written,
        "status": status,
        "reasons": reasons,
        "kept": kept,
    }


def _process_chunk(args):
    lines, offset = args
    out = []
    for k, line in enumerate(lines):
        row = json.loads(line)
        res = process_text(row.get("text") or "")
        out.append((offset + k, res))
    return out


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run_source(name: str, path: str, out_dir: Path, workers: int, chunk: int = 2000) -> dict:
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    jobs = [(lines[i : i + chunk], i) for i in range(0, len(lines), chunk)]
    results = [None] * len(lines)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(_process_chunk, jobs):
            for idx, res in part:
                results[idx] = res

    counts = Counter()
    span_counts = Counter()
    amb_spans = Counter()
    status_counts = Counter()
    reason_counts = Counter()
    kept_counts = Counter()
    out_path = out_dir / f"{name}_numbers.jsonl"
    fail_path = out_dir / f"{name}_text_written_failures.jsonl"
    member_rows = []
    with open(out_path, "w", encoding="utf-8") as fo, open(fail_path, "w", encoding="utf-8") as ff:
        for idx, (line, res) in enumerate(zip(lines, results, strict=True)):
            types = {sp["type"] for sp in res["spans"]}
            for sp in res["spans"]:
                span_counts[sp["type"]] += 1
            for t in types:
                counts[f"rows_{t}"] += 1
            if res["ambiguous"]:
                counts["rows_ambiguous"] += 1
                for w, _ in res["ambiguous"]:
                    amb_spans[w] += 1
                if not res["spans"]:
                    counts["rows_ambiguous_only"] += 1
            if not res["spans"]:
                continue
            row = json.loads(line)
            assert "number_spans" not in row and "text_written" not in row
            row["number_spans"] = res["spans"]
            row["text_written"] = res["written"]
            row["text_written_status"] = res["status"]
            fo.write(json.dumps(row, ensure_ascii=False) + "\n")
            status_counts[res["status"]] += 1
            for r in set(res["reasons"]):
                reason_counts[r] += 1
            for r in res["kept"]:
                kept_counts[r] += 1
            if res["reasons"]:
                ff.write(
                    json.dumps(
                        {
                            "source": name,
                            "line": idx + 1,
                            "id": row.get("id"),
                            "reasons": res["reasons"],
                            "text": row["text"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            member_rows.append({"source": name, "line": idx + 1, "id": row.get("id")})
            counts["hit_rows"] += 1
    return {
        "name": name,
        "source_path": path,
        "lines": lines,
        "results": results,
        "members": member_rows,
        "summary": {
            "source_rows": len(lines),
            "hit_rows": counts["hit_rows"],
            "hit_rate": round(counts["hit_rows"] / max(1, len(lines)), 6),
            "rows_by_type": {t: counts[f"rows_{t}"] for t in SPAN_TYPES},
            "spans_by_type": {t: span_counts[t] for t in SPAN_TYPES},
            "ambiguous": {
                "rows_with_ambiguous_word": counts["rows_ambiguous"],
                "rows_ambiguous_only_not_hit": counts["rows_ambiguous_only"],
                "word_occurrences": {w: amb_spans[w] for w in sorted(AMBIGUOUS)},
            },
            "text_written_status": {s: status_counts[s] for s in ["changed", "unchanged", "fallback_failed_check"]},
            "text_written_fail_reasons": dict(sorted(reason_counts.items())),
            "spans_kept_spoken_by_guard": dict(sorted(kept_counts.items())),
            "out_file": out_path.name,
            "failures_file": fail_path.name,
        },
    }


def write_samples(src: dict, out_dir: Path, n: int, seed: int) -> None:
    rng = random.Random(seed)
    hits = [i for i, r in enumerate(src["results"]) if r["spans"]]
    misses = [i for i, r in enumerate(src["results"]) if not r["spans"]]
    changed = [i for i in hits if src["results"][i]["status"] == "changed"]
    path = out_dir / f"qa_samples_{src['name']}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for group, pool in [("hit", hits), ("miss", misses), ("changed", changed)]:
            for i in rng.sample(pool, min(n, len(pool))):
                row = json.loads(src["lines"][i])
                r = src["results"][i]
                f.write(
                    json.dumps(
                        {
                            "group": group,
                            "line": i + 1,
                            "text": row.get("text"),
                            "spans": [(s["text"], s["type"]) for s in r["spans"]],
                            "ambiguous": [w for w, _ in r["ambiguous"]],
                            "text_written": r["written"],
                            "status": r["status"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", action="append", required=True, help="name=path.jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--qa-samples", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--source-uri", action="append", default=[], help="name=az://... recorded in summary")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    uris = dict(x.split("=", 1) for x in args.source_uri)
    summary = {
        "script": Path(__file__).name,
        "script_sha256": sha256_file(__file__),
        "line_numbering": "1-based line number in the source JSONL",
        "sources": {},
    }
    members = []
    for spec in args.input:
        name, path = spec.split("=", 1)
        src = run_source(name, path, out_dir, args.workers)
        s = src["summary"]
        s["source_uri"] = uris.get(name, path)
        s["source_sha256"] = sha256_file(path)
        s["source_bytes"] = os.path.getsize(path)
        s["out_sha256"] = sha256_file(out_dir / s["out_file"])
        s["out_bytes"] = os.path.getsize(out_dir / s["out_file"])
        summary["sources"][name] = s
        members.extend(src["members"])
        write_samples(src, out_dir, args.qa_samples, args.seed)
        print(name, json.dumps(s, ensure_ascii=False), flush=True)
    with open(out_dir / "membership.jsonl", "w", encoding="utf-8") as f:
        for m in members:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    import recipe.phimm.utils.open_asr_normalizer.upstream.normalizer as norm_mod

    summary["normalizer_module"] = norm_mod.__file__
    summary["normalizer_sha256"] = sha256_file(norm_mod.__file__)
    summary["membership_sha256"] = sha256_file(out_dir / "membership.jsonl")
    summary["membership_rows"] = len(members)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
