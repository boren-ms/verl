# Copyright 2026 Individual Contributor: Bo Ren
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

"""English normalizers used by v0 training rewards and validation."""

from recipe.phimm.utils.open_asr_normalizer.hf_english_normalizer import _HFEnglishTextNormalizer
from recipe.phimm.utils.open_asr_normalizer.normalizer import EnglishTextNormalizer
from recipe.phimm.utils.shared import is_list

TN_DICT = {
    "identity": lambda text: text,
    "openasr_en": EnglishTextNormalizer(),
    "hf_english": _HFEnglishTextNormalizer(),
}


def default_tn_name(lang="english"):
    """Select the source recipe's English training normalizer."""
    if (lang or "english").strip().lower() not in {"english", "en"}:
        raise ValueError(f"The v0 recipe supports English normalization, got {lang!r}")
    return "openasr_en"


def text_norm(txt, name=None):
    """Normalize a string or a sequence of strings."""
    norm = TN_DICT[name or "openasr_en"]
    if isinstance(txt, str):
        return norm(txt.strip())
    if is_list(txt):
        return [norm(x.strip()) for x in txt]
    raise ValueError(f"Expected a string or a list of strings, got {type(txt)}")
