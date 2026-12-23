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
import jiwer.transforms as tr
from whisper_normalizer.basic import BasicTextNormalizer
from whisper_normalizer.english import EnglishTextNormalizer

from recipe.phimm.utils.open_asr_normalizer import BasicMultilingualTextNormalizer as OpenASRMultilingualNormalizer
from recipe.phimm.utils.open_asr_normalizer import EnglishTextNormalizer as LegacyOpenASREnglishNormalizer
from recipe.phimm.utils.open_asr_normalizer import PortugueseNormalizer as OpenASRPortugueseNormalizer
from recipe.phimm.utils.open_asr_normalizer.hf_english_normalizer import _HFEnglishTextNormalizer
from recipe.phimm.utils.open_asr_normalizer.upstream.normalizer import EnglishTextNormalizer as OpenASREnglishNormalizer
from recipe.phimm.utils.shared import is_list


def identity(text):
    """Identity normalization function."""
    return text


def lower(text):
    """Lowercase normalization function."""
    return text.lower()


def voi_hi(text):
    """Use the exact voi-oiwer Hindi evaluation preprocessing, preserving vowel marks.

    This normalizes a single text, not a reference lattice. Selecting
    ``text_norm: openasr_ml`` explicitly retains the legacy Hindi behavior.
    """
    try:
        from voi_oiwer import standardize_hypothesis
    except ImportError as exc:
        raise ImportError("Install voi-oiwer==0.1.4 to normalize Hindi training rewards.") from exc

    return " ".join(standardize_hypothesis(text, "hi"))


_SIMPLE_NORM = tr.Compose(
    [
        tr.ToLowerCase(),
        tr.RemovePunctuation(),
        tr.RemoveWhiteSpace(replace_by_space=True),
        tr.RemoveMultipleSpaces(),
        tr.Strip(),
        tr.ReduceToSingleSentence(),
    ]
)


TN_DICT = {
    "english": EnglishTextNormalizer(),
    "identity": identity,
    "lower": lower,
    "basic": BasicTextNormalizer(),
    "simple": _SIMPLE_NORM,
    # Same pinned upstream normalizer as English evaluation (reward/asr_eval.py).
    "openasr_en": OpenASREnglishNormalizer(),
    # Pre-alignment openasr_en, kept to reproduce earlier experiments.
    "openasr_en_legacy": LegacyOpenASREnglishNormalizer(),
    "hf_english": _HFEnglishTextNormalizer(),
    "openasr_ml": OpenASRMultilingualNormalizer(),
    "voi_hi": voi_hi,
    "openasr_pt": OpenASRPortugueseNormalizer(remove_diacritics=False),
}


def default_tn_name(lang="english"):
    """Use evaluation-equivalent Hindi normalization; retain other language defaults."""
    lang = (lang or "english").lower().strip()
    if lang in ("hindi", "hi", "hi_in", "hi-in"):
        return "voi_hi"
    return "openasr_en" if lang == "english" else "openasr_ml"


def text_norm(txt, name=None):
    """Normalize tokens by removing leading and trailing whitespace."""
    name = name or "english"  # Default to EnglishTextNormalizer
    norm = TN_DICT[name]
    if isinstance(txt, str):
        return norm(txt.strip())
    elif is_list(txt):
        return [norm(x) for x in txt]
    else:
        raise ValueError(f"Unsupported type for text normalization: {type(txt)}. Expected str or list of str.")
