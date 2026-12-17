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
"""OpenASR-ML scoring with the Open ASR Leaderboard metric alongside the legacy one.

The legacy fields (``score``, ``wer``/``cer``, ``n_err``, ``n_ref``) are those of the
scorer each dataset used before, so existing ``p_err`` metrics are unchanged. The
``lb_*`` fields follow huggingface/open_asr_leaderboard@7696cace21 multilingual
scoring (``score_results(..., multilingual=True)``) and aggregate to ``lb_p_err``.
Languages without a legacy scorer (Armenian, Urdu) report the leaderboard counts in
both sets of fields.
"""

from recipe.phimm.reward.asr_response import get_hyp_text
from recipe.phimm.utils.languages import LANG_CODE_TO_NAME, get_language_code

# Languages that only have leaderboard scoring: their legacy fields mirror it.
LB_ONLY_LANGUAGES = {"hy", "ur"}
_NAME_TO_CODE = {name.casefold(): code for code, name in LANG_CODE_TO_NAME.items()}


def lb_language_code(language: str) -> str:
    """ISO code for a dataset language name, including names outside ``LANGUAGES`` (Armenian)."""
    language = language.lower().strip()
    code = get_language_code(language)
    if code == language and language in _NAME_TO_CODE:
        return _NAME_TO_CODE[language]
    return code


def measure_openasr_ml_lb(hyp_text, ground_truth, lang):
    """Leaderboard error counts of one utterance: normalized refs may be empty (ref_len 0)."""
    from recipe.phimm.utils.open_asr_normalizer.upstream.multilingual import align_pair, is_target_text_in_range

    if not is_target_text_in_range(ground_truth or ""):
        # run_eval_ml.py drops these rows before scoring.
        return {"lb_n_err": 0, "lb_n_ref": 0, "lb_n_ins": 0, "lb_n_del": 0, "lb_n_sub": 0, "lb_wer": 0.0}
    counts = align_pair(ground_truth, hyp_text or "", lang)
    n_ref = counts["ref_len"]
    return {
        "lb_wer": counts["total"] / n_ref if n_ref else float(counts["total"] > 0),
        "lb_n_err": counts["total"],
        "lb_n_ref": n_ref,
        "lb_n_ins": counts["ins"],
        "lb_n_del": counts["del"],
        "lb_n_sub": counts["sub"],
    }


def openasr_ml_lb_eval(solution_str: str | list[str], ground_truth, **kwargs):
    """Return the legacy OpenASR-ML result plus leaderboard ``lb_*`` counts."""
    from recipe.phimm.reward.asr_eval import openasr_eval

    extra_info = kwargs.get("extra_info") or {}
    lang = lb_language_code(extra_info.get("language", kwargs.get("language", "")))
    hyp_text = get_hyp_text(solution_str, version=kwargs.get("version"))
    lb = measure_openasr_ml_lb(hyp_text, ground_truth, lang)
    if lang in LB_ONLY_LANGUAGES:
        legacy = {
            "score": 1.0 - lb["lb_wer"],
            "wer": lb["lb_wer"],
            "n_err": lb["lb_n_err"],
            "n_ref": lb["lb_n_ref"],
        }
    else:
        # openasr_eval dispatches the pinned zh/vi snapshot rows to the MOE expansion scorer.
        legacy = openasr_eval(solution_str, ground_truth, **kwargs)
    return {**legacy, **lb}
