# Source: MoE@18143a6e:phyagi/eval/utils/normalizer/chinese_normalizer.py
# MIT License
#
# Copyright (c) Microsoft Corporation.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE

import re
import unicodedata

import regex

from .expansion_normalizer import remove_symbols_keep_marks
from .normalizer import remove_non_speech_annotations


VULGAR_FRACTION_RE = re.compile(r"(\d?)([¼-¾⅐-⅞])")
SPACE_NEXT_TO_HAN_RE = regex.compile(
    r"(?<=\p{Han})\s+|\s+(?=\p{Han})"
)


def _split_vulgar_fraction(match):
    fraction = unicodedata.normalize(
        "NFKC",
        match.group(2),
    ).replace("⁄", "/")
    if match.group(1):
        return f"{match.group(1)} {fraction}"
    return fraction


class ChineseTextNormalizer:
    """Normalize Mandarin references and hypotheses for character scoring."""

    def __init__(self):
        self._t2s = None
        self._number_normalizer = None

    def _load(self):
        import opencc
        from wetext import Normalizer

        self._t2s = opencc.OpenCC("t2s")
        self._number_normalizer = Normalizer(
            lang="zh",
            operator="tn",
        )

    def __call__(self, text):
        if self._number_normalizer is None:
            self._load()
        text = VULGAR_FRACTION_RE.sub(
            _split_vulgar_fraction,
            text,
        )
        text = unicodedata.normalize("NFKC", text)
        text = self._t2s.convert(text)
        text = text.lower()
        text = remove_non_speech_annotations(text)
        text = re.sub(r"[()]", " ", text)
        text = SPACE_NEXT_TO_HAN_RE.sub("", text)
        text = self._number_normalizer.normalize(text)
        text = text.replace("〇", "零")
        text = remove_symbols_keep_marks(text)
        text = regex.sub(r"[^\w\s]", " ", text)
        return re.sub(r"\s+", " ", text).strip()
