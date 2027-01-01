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
"""生产版 clean_v4 纯函数；来源 asr-exp-results@847d5138 的 clean_v4_generate.py。"""

import re
from dataclasses import dataclass

KEEP_DOUBLE = frozenset(
    {
        "had",
        "that",
        "is",
        "very",
        "so",
        "bye",
        "no",
        "yeah",
        "now",
        "well",
        "really",
        "go",
        "ha",
        "oh",
        "fall",
        "spring",
        "summer",
        "winter",
        "yes",
        "okay",
        "ok",
        "la",
        "na",
        "da",
        "hey",
        "much",
        "far",
        "long",
        "her",
    }
)

_WORD_TOK_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*", re.I)


def extract_word_tokens(text: str) -> list[str]:
    return [m.group(0).lower() for m in _WORD_TOK_RE.finditer(text)]


def is_subsequence(orig: str, cleaned: str) -> bool:
    orig_toks = extract_word_tokens(orig)
    clean_toks = extract_word_tokens(cleaned)
    it = iter(orig_toks)
    return all(tok in it for tok in clean_toks)


# Patch 1: Add hesitation tokens to KEEP_DOUBLE so "uh, uh" / "um, um" are NEVER collapsed.
_HES_TOKENS = frozenset(
    {"uh", "uhh", "um", "umm", "uhm", "er", "erm", "ah", "ahh", "eh", "hm", "hmm", "mm", "mmm", "mhm"}
)
KEEP_DOUBLE_V4 = KEEP_DOUBLE | _HES_TOKENS

_PUNCT_STRIP_RE = re.compile(r"[^\w']+")
_SENT_END_RE = re.compile(r"[.?!][\"')\]]*$")
_COMMA_END_RE = re.compile(r"[,;:][\"')\]]*$")
_LEAD_PUNCT_RE = re.compile(r"^[\s,;:]+")
_NUMBER_TOK_RE = re.compile(r"\$?\d+(?:[.,:/-]\d+)*%?")
_HES_PATTERNS_RE = re.compile(r"\b(?:a+h+m*|e+h+m*|e+r+m*|h+m+|m{2,}|m+h+m*|u+h+m*|u+m+h*)\b", re.I)

_YOU_KNOW_SUBSTANTIVE_PREV = frozenset(
    {
        "as",
        "of",
        "if",
        "what",
        "that",
        "which",
        "who",
        "when",
        "where",
        "since",
        "because",
        "whether",
        "do",
        "did",
        "don't",
        "didn't",
        "all",
        "both",
        "some",
        "most",
    }
)
_DISCOURSE_KEEP_COMMA_PREV = frozenset({"yes", "no", "well", "so", "okay", "ok", "right", "sure", "and", "but"})
_COMMA_PREP_KEEP = frozenset(
    {"in", "on", "at", "for", "with", "to", "from", "of", "about", "by", "as", "into", "over", "out", "up", "down"}
)
_FILLER_STATS_RE = {
    "uh": re.compile(r"\buh+\b", re.I),
    "um": re.compile(r"\bum+\b", re.I),
    "you_know": re.compile(r"\byou\s+know\b", re.I),
    "i_mean": re.compile(r"\bi\s+mean\b", re.I),
    "adjacent_word_repeats": re.compile(r"\b(\w+)\s+\1\b", re.I),
}


def _norm_key(tok: str) -> str:
    return _PUNCT_STRIP_RE.sub("", tok.lower())


def _has_digit(s: str) -> bool:
    return any(ch.isdigit() for ch in s)


def _ends_sentence(tok: str) -> bool:
    return bool(_SENT_END_RE.search(tok))


def _ends_comma(tok: str) -> bool:
    return bool(_COMMA_END_RE.search(tok))


def _strip_trailing_comma(tok: str) -> str:
    return re.sub(r"[,;]+$", "", tok)


def _first_alpha_is_upper(text: str) -> bool | None:
    for ch in text:
        if ch.isalpha():
            return ch.isupper()
    return None


def _count_hes(text: str) -> int:
    return len(_HES_PATTERNS_RE.findall(text))


def _surface_audit(orig: str, cleaned: str) -> dict[str, int]:
    c_orig = _first_alpha_is_upper(orig)
    c_clean = _first_alpha_is_upper(cleaned)
    up_orig = sum(1 for w in orig.split() if _first_alpha_is_upper(w))
    up_clean = sum(1 for w in cleaned.split() if _first_alpha_is_upper(w))
    return {
        "cap_start_changed": int(c_orig != c_clean),
        "cap_up_increased": int(up_clean > up_orig),
        "period_changed": int(orig.count(".") != cleaned.count(".")),
        "qmark_changed": int(orig.count("?") != cleaned.count("?")),
        "itn_num_changed": int(_NUMBER_TOK_RE.findall(orig) != _NUMBER_TOK_RE.findall(cleaned)),
        "hes_changed": int(_count_hes(orig) != _count_hes(cleaned)),
        "subseq_violation": int(not is_subsequence(orig, cleaned)),
        "empty_after_clean": int(bool(orig.strip()) and not bool(cleaned.strip())),
    }


def _clean_v4_core(text: str) -> str:
    if not text or not text.strip():
        return text

    toks = text.split()
    if not toks:
        return text

    # Step 1: Delete ONLY comma-delimited interjection "you know" (NEVER "I mean", NEVER hesitations,
    # NEVER partial words, NEVER terminal-punct "you know.", NEVER sentence-initial cap-unsafe "You know, <lower>").
    out: list[str] = []
    i = 0
    while i < len(toks):
        if i + 1 < len(toks):
            k1, k2 = _norm_key(toks[i]), _norm_key(toks[i + 1])
            if (k1, k2) == ("you", "know"):
                prev_has_comma = bool(out) and _ends_comma(out[-1])
                next_has_comma = _ends_comma(toks[i + 1])
                prev_word_key = _norm_key(out[-1]) if out else ""
                is_substantive_yk = (not prev_has_comma) and (prev_word_key in _YOU_KNOW_SUBSTANTIVE_PREV)
                is_sent_start = (not out) or _ends_sentence(out[-1])
                next_tok = toks[i + 2] if i + 2 < len(toks) else ""
                next_is_upper = bool(_first_alpha_is_upper(next_tok))
                orig_is_upper = bool(_first_alpha_is_upper(toks[i]))
                sent_start_cap_safe = (not is_sent_start) or (not orig_is_upper) or next_is_upper

                if (
                    not is_substantive_yk
                    and sent_start_cap_safe
                    and (prev_has_comma or next_has_comma)
                    and not _ends_sentence(toks[i])
                    and not _ends_comma(toks[i])
                    and not _ends_sentence(toks[i + 1])
                ):
                    if prev_has_comma and next_has_comma:
                        if prev_word_key not in _DISCOURSE_KEEP_COMMA_PREV:
                            out[-1] = _strip_trailing_comma(out[-1])
                    elif prev_has_comma and not next_has_comma:
                        if i + 2 >= len(toks) or prev_word_key not in _DISCOURSE_KEEP_COMMA_PREV:
                            out[-1] = _strip_trailing_comma(out[-1])
                    i += 2
                    continue
        out.append(toks[i])
        i += 1
    toks = out

    # Step 2: Iteratively remove adjacent repeated bigrams and unigrams.
    # Patch 1: KEEP_DOUBLE_V4 includes hesitations (uh/um/er/ah/hmm/mm).
    # Patch 2: Protect ANY token containing digits (not just pure isdigit()).
    changed = True
    while changed:
        changed = False
        out = []
        i = 0
        while i < len(toks):
            k = _norm_key(toks[i])
            # Bigram repeat
            if (
                len(out) >= 2
                and i + 1 < len(toks)
                and not _ends_sentence(out[-2])
                and not _ends_sentence(out[-1])
                and not _ends_sentence(toks[i])
            ):
                k_p2, k_p1 = _norm_key(out[-2]), _norm_key(out[-1])
                k_n1 = _norm_key(toks[i + 1])
                if (
                    k_p2
                    and k_p1
                    and k_p2 == k
                    and k_p1 == k_n1
                    and not _has_digit(out[-2])
                    and not _has_digit(out[-1])
                    and not _has_digit(toks[i])
                    and not _has_digit(toks[i + 1])
                    and k_p2 not in _HES_TOKENS
                    and k_p1 not in _HES_TOKENS
                ):
                    if _ends_comma(out[-2]) and not _ends_comma(toks[i]):
                        out[-2] = _strip_trailing_comma(out[-2])
                    out[-1] = toks[i + 1]
                    i += 2
                    changed = True
                    continue

            # Unigram repeat
            if (
                out
                and k
                and not _has_digit(out[-1])
                and not _has_digit(toks[i])
                and k not in KEEP_DOUBLE_V4
                and not _ends_sentence(out[-1])
                and not (_ends_comma(out[-1]) and k in _COMMA_PREP_KEEP)
                and _norm_key(out[-1]) == k
            ):
                if _first_alpha_is_upper(out[-1]) and not _first_alpha_is_upper(toks[i]):
                    m_tail = re.search(r"([,.;:?!\"')\]-]+)$", toks[i])
                    base = re.sub(r"[,.;:?!\"')\]-]+$", "", out[-1])
                    out[-1] = base + (m_tail.group(1) if m_tail else "")
                else:
                    out[-1] = toks[i]
                i += 1
                changed = True
                continue

            out.append(toks[i])
            i += 1
        toks = out

    # Step 3: Minimal whitespace & duplicate-comma cleanup only
    t = " ".join(toks)
    t = _LEAD_PUNCT_RE.sub("", t)
    t = re.sub(r"\s+([,.?!;:])", r"\1", t)
    t = re.sub(r"([,.?!;:])(\s*[,;])+", r"\1", t)
    t = re.sub(r",\s*([.?!])", r"\1", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    return t


def clean_v4(text: str) -> tuple[str, bool, dict[str, int]]:
    """Production clean_v4 with Patch 3 fail-closed per-row invariant guard.

    Returns ``(final_text, reverted_by_guard, trigger_reasons)``.
    """
    cleaned = _clean_v4_core(text)
    inv = _surface_audit(text, cleaned)
    if any(inv.values()):
        # Fail-closed: revert to original text if ANY invariant is violated
        return text, True, {k: v for k, v in inv.items() if v}
    return cleaned, False, {}


@dataclass(frozen=True)
class CleanResult:
    text: str
    changed: bool
    removed_words: int
    you_know_removed: int
    repeat_removed: int
    guard_rejected: bool
    reasons: tuple[str, ...]


def clean_display_body(text: str) -> CleanResult:
    """保留生产规则；只有实际删词才触发，空白/标点规范化不构成候选。"""
    cleaned, rejected, reasons = clean_v4(text)
    removed = max(0, len(extract_word_tokens(text)) - len(extract_word_tokens(cleaned)))
    you_know = max(
        0, len(_FILLER_STATS_RE["you_know"].findall(text)) - len(_FILLER_STATS_RE["you_know"].findall(cleaned))
    )
    changed = not rejected and removed > 0 and bool(cleaned.strip()) and cleaned != text
    return CleanResult(
        cleaned if changed else text,
        changed,
        removed if changed else 0,
        you_know if changed else 0,
        max(0, removed - 2 * you_know) if changed else 0,
        rejected,
        tuple(reasons),
    )
