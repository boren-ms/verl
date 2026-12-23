# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/huggingface/open_asr_leaderboard/tree/7696cace21
# Repository LICENSE applies; original notices retained.

# Vendored from huggingface/open_asr_leaderboard@7696cace21 (evaluation only).
# Sources, copied verbatim apart from imports and these comments:
#   normalizer/data_utils.py: FILLER_WORDS, MultilingualNormalizer, ml_normalizer
#   normalizer/eval_utils.py: CER_LANGUAGES, split_characters, normalize_compound_pairs,
#                             _normalize/_align_pair (multilingual scoring of one pair)
import re
from difflib import SequenceMatcher

import num2words
import regex

from .armenian_normalizer import ArmenianTextNormalizer
from .chinese_normalizer import ChineseTextNormalizer
from .normalizer import BasicMultilingualTextNormalizer
from .urdu_normalizer import UrduTextNormalizer

# --- normalizer/eval_utils.py ---
# Languages scored with CER instead of WER: they are written without spaces
# between words, so every character of the normalized text is one token.
CER_LANGUAGES = {"zh"}


def split_characters(text: str):
    """Drop all whitespace and return one token per character (grapheme)."""
    return tuple(regex.findall(r"\X", "".join(text.split())))


def normalize_compound_pairs(refs, preds):
    """Align compound word boundaries between ref/pred pairs.

    When a mismatch region has identical characters ignoring whitespace,
    normalize both sides to the joined form.
    """
    new_refs, new_preds = [], []
    for ref_text, pred_text in zip(refs, preds):
        ref_words = ref_text.split()
        pred_words = pred_text.split()

        sm = SequenceMatcher(None, ref_words, pred_words)
        new_rw, new_pw = [], []

        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                new_rw.extend(ref_words[i1:i2])
                new_pw.extend(pred_words[j1:j2])
            else:
                rc = "".join(ref_words[i1:i2])
                pc = "".join(pred_words[j1:j2])
                if rc == pc:
                    new_rw.append(rc)
                    new_pw.append(pc)
                else:
                    new_rw.extend(ref_words[i1:i2])
                    new_pw.extend(pred_words[j1:j2])

        new_refs.append(" ".join(new_rw))
        new_preds.append(" ".join(new_pw))
    return new_refs, new_preds


# --- normalizer/data_utils.py ---
# Language-specific filler words / hesitations, removed when the matching
# lang= is passed to the multilingual normalizer. Multi-word entries are
# supported (matched on whitespace boundaries). Currently empty
FILLER_WORDS = {}


class MultilingualNormalizer(BasicMultilingualTextNormalizer):
    """BasicMultilingualTextNormalizer with optional number normalization.

    Call with just text for standard normalization (backward-compatible).
    Pass lang= to also convert digits to words via num2words and remove
    language-specific filler words (see FILLER_WORDS).
    """

    def __init__(self, remove_diacritics: bool = True):
        super().__init__(remove_diacritics)
        self._language_normalizers = {
            "hy": ArmenianTextNormalizer(),
            "zh": ChineseTextNormalizer(),
            "ur": UrduTextNormalizer(),
        }
        # Pre-compile filler patterns. Each filler word is passed through the
        # base normalization itself, so the pattern matches the normalized
        # text exactly (base normalization may strip punctuation such as "…"
        # or combining marks). Longest-first so that multi-word and longer
        # variants match before their prefixes. Matched on whitespace
        # boundaries ((?<!\S) / (?!\S)) rather than \b, which is unreliable
        # next to combining marks.
        self._filler_patterns = {}
        base_normalize = super().__call__
        for lang, words in FILLER_WORDS.items():
            normalized_words = {base_normalize(w) for w in words}
            normalized_words.discard("")
            self._filler_patterns[lang] = re.compile(
                r"(?<!\S)(?:"
                + "|".join(re.escape(w) for w in sorted(normalized_words, key=len, reverse=True))
                + r")(?!\S)"
            )

    def _remove_fillers(self, text, lang):
        pattern = self._filler_patterns.get(lang)
        if pattern is None:
            return text
        text = pattern.sub("", text)
        return re.sub(r"\s+", " ", text).strip()

    def _normalize_numbers(self, text, lang):
        # Join space-separated thousand groups (e.g. "10 000" -> "10000")
        text = re.sub(r"(\d)\s+(\d{3})\b", r"\1\2", text)

        # Convert remaining digit sequences to words
        def _replace(m):
            try:
                return num2words.num2words(int(m.group()), lang=lang)
            except Exception:
                return m.group()

        return re.sub(r"\d+", _replace, text)

    @staticmethod
    def _normalize_vi_numbers(text):
        # Vietnamese conventions, applied before punctuation is stripped: "." groups thousands
        # ("10.000"), "," is the decimal separator ("3,5" -> "3 phẩy 5", leading zeros read as
        # "không"), and "%" is read "phần trăm". Otherwise "3,5%" would become "ba năm" and
        # "1.234.567" would be split into three numbers. Same rule as the Open TTS Leaderboard
        # normalizer (huggingface/open-tts-leaderboard#35).
        text = re.sub(r"(?<=\d)\.(?=\d{3}\b)", "", text)

        def _decimal(m):
            frac = m.group(2)
            zeros = len(frac) - len(frac.lstrip("0"))
            return " ".join(
                [m.group(1), "phẩy"] + ["không"] * zeros + ([frac[zeros:]] if frac[zeros:] else [])
            )

        text = re.sub(r"(\d+),(\d+)", _decimal, text)
        return text.replace("%", " phần trăm")

    # Vietnamese has two accepted tone-mark placements for open syllables ending in
    # "oa", "oe", "uy": traditional "hóa", "khỏe", "thủy" and modern "hoá", "khoẻ", "thuỷ".
    # References and models mix both, so the modern form is mapped to the traditional
    # one. Only open syllables are touched ("hoán", "khuyết" keep their marks), and
    # "qu" + "y" is left alone ("quý" is written the same in both styles).
    _VI_TONE_MOVES = [
        ("o", "àáảãạ", "òóỏõọ", "a"),
        ("o", "èéẻẽẹ", "òóỏõọ", "e"),
        ("u", "ỳýỷỹỵ", "ùúủũụ", "y"),
    ]
    _VI_TONE_PATTERNS = [
        (re.compile(r"(?<!q)" + first + "([" + marked + "])(?!\\w)"), dict(zip(marked, moved)), second)
        for first, marked, moved, second in _VI_TONE_MOVES
    ]

    @classmethod
    def _normalize_vi_tone_placement(cls, text):
        for pattern, moved, second in cls._VI_TONE_PATTERNS:
            text = pattern.sub(lambda m: moved[m.group(1)] + second, text)
        return text

    def __call__(self, s, lang=None):
        language_normalizer = self._language_normalizers.get(lang)
        if language_normalizer is not None:
            return language_normalizer(s)

        if lang == "vi":
            s = self._normalize_vi_numbers(s)
        s = super().__call__(s)
        if lang == "vi":
            s = self._normalize_vi_tone_placement(s)
        if lang is not None:
            s = self._remove_fillers(s, lang)
            s = self._normalize_numbers(s, lang)
        return s


ml_normalizer = MultilingualNormalizer(remove_diacritics=False)


# --- normalizer/data_utils.py: is_target_text_in_range (run_eval_ml.py filters raw references with it) ---
def is_target_text_in_range(ref):
    if ref.strip() == "ignore time segment in scoring":
        return False
    else:
        return ref.strip() != ""


# --- normalizer/eval_utils.py: _align_pair(job) for a non-English language with multilingual=True ---
def align_pair(ref, pred, language):
    """Normalize one (reference, prediction) pair and align it, as score_results scores it."""
    from kaldialign import edit_distance

    ref, pred = ml_normalizer(ref, lang=language), ml_normalizer(pred, lang=language)
    if language in CER_LANGUAGES:
        # Character-level scoring, one token per character, so compound
        # word boundaries do not apply.
        return edit_distance(split_characters(ref), split_characters(pred), merge_compounds=False)
    # Align compound word boundaries (e.g. German/Italian compounds)
    # before scoring, so split-vs-joined spelling doesn't count as an error.
    (ref,), (pred,) = normalize_compound_pairs([ref], [pred])
    # kaldialign with merge_compounds=True, so that split compounds (e.g.
    # "white paper" vs "whitepaper") count as 0 errors in either direction.
    return edit_distance(tuple(ref.split()), tuple(pred.split()), merge_compounds=True)
