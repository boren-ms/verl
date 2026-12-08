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

"""English OpenASR validation used by the v0 training recipe."""

from recipe.phimm.reward.asr_response import get_hyp_text
from recipe.phimm.utils.open_asr_normalizer.hf_english_normalizer import _HFEnglishTextNormalizer

_hf_english_normalizer = _HFEnglishTextNormalizer()


def measure_openasr_en_wer(hyp_text, ground_truth):
    """Measure English WER with the normalization used by ``openasr_en_eval``."""
    from kaldialign import batch_error_rate

    ref_words = tuple(_hf_english_normalizer(ground_truth.strip()).split())
    hyp_words = tuple(_hf_english_normalizer(hyp_text.strip()).split())
    result = batch_error_rate([ref_words], [hyp_words], merge_compounds=True)
    n_ref = max(result["ref_len"], 1)
    return {
        "wer": result["total"] / n_ref,
        "n_err": result["total"],
        "n_ref": n_ref,
        "n_ins": result["ins"],
        "n_del": result["del"],
        "n_sub": result["sub"],
        "normalized_ref": " ".join(ref_words),
        "normalized_hyp": " ".join(hyp_words),
    }


def openasr_en_eval(solution_str: str | list[str], ground_truth, **kwargs):
    """Return HF compound-aware WER and keyword error counts."""
    from recipe.phimm.reward.asr_measure import compute_kw_score

    extra_info = kwargs.get("extra_info") or {}
    hyp_text = get_hyp_text(solution_str, version=kwargs.get("version"))
    result = measure_openasr_en_wer(hyp_text, ground_truth)
    keyword_result = compute_kw_score(
        ground_truth,
        hyp_text,
        keywords=extra_info.get("keywords"),
        text_norm="hf_english",
        tgt_lang="english",
        include_char=False,
    )
    return {
        "score": 1.0 - result["wer"],
        "wer": result["wer"],
        "n_err": result["n_err"],
        "n_ref": result["n_ref"],
        "nb_err": keyword_result["kw_nerr"],
        "nb_ref": keyword_result["kw_nref"],
    }
