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
import re
import unicodedata

from recipe.phimm.reward.asr_response import get_asr_text, get_hyp_text, parse_response_outputs
from recipe.phimm.utils.languages import get_language_code
from recipe.phimm.utils.open_asr_normalizer.upstream.normalizer import EnglishTextNormalizer

_english_eval_normalizer = EnglishTextNormalizer()


def measure_basic_wer(hyp_text, ground_truth):
    """Count BasicTextNormalizer tokens without compound merging or English number rewriting."""
    from kaldialign import edit_distance

    from recipe.phimm.utils.tn import TN_DICT

    ref_words = TN_DICT["basic"](ground_truth).split()
    hyp_words = TN_DICT["basic"](hyp_text).split()
    result = edit_distance(ref_words, hyp_words)
    return {
        "wer": result["total"] / max(len(ref_words), 1),
        "n_err": result["total"],
        "n_ref": len(ref_words),
        "n_ins": result["ins"],
        "n_del": result["del"],
        "n_sub": result["sub"],
    }


def openasr_canonical_basic_eval(solution_str: str | list[str], ground_truth, **kwargs):
    """Evaluate canonical references and canonical entity keywords with basic normalization."""
    from recipe.phimm.reward.asr_measure import compute_kw_score

    extra_info = kwargs.get("extra_info") or {}
    hyp_text = get_hyp_text(solution_str, version=kwargs.get("version"))
    result = measure_basic_wer(hyp_text, ground_truth)
    keyword_result = compute_kw_score(
        ground_truth,
        hyp_text,
        keywords=extra_info.get("keywords") or [],
        text_norm="basic",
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
        "word_kw": keyword_result["word_kw"],
        "keyword": keyword_result["keyword"],
    }


def _measure_hf_english_wer(hyp_text, ground_truth):
    """Pre-upstream English WER (HF normalizer, compound-aware), kept for comparison with older runs."""
    from kaldialign import batch_error_rate

    from recipe.phimm.utils.open_asr_normalizer.hf_english_normalizer import _HFEnglishTextNormalizer

    normalize = _HFEnglishTextNormalizer()
    ref_words = tuple(normalize(ground_truth.strip()).split())
    hyp_words = tuple(normalize(hyp_text.strip()).split())
    result = batch_error_rate([ref_words], [hyp_words], merge_compounds=True)
    n_ref = max(result["ref_len"], 1)
    return {"wer": result["total"] / n_ref, "n_err": result["total"], "n_ref": n_ref}


def dai_en_eval(solution_str: str | list[str], ground_truth, **kwargs):
    """Score separate English channels with the official DAI toolkit.

    Install the pinned benchmark toolkit and its English dependencies on every
    evaluator. Counts retain the true denominator, including empty references.
    HF compound-aware counts are supplementary for comparison with older runs.
    """
    from dai_asr_i18n.scoring import score_pair

    hypothesis = get_hyp_text(solution_str, version=kwargs.get("version"))
    result = score_pair(ground_truth, hypothesis, language="en", metric="wer")
    previous = _measure_hf_english_wer(hypothesis, ground_truth)
    counts = result.counts
    return {
        "score": 1.0 - result.value,
        "wer": result.value,
        "n_err": counts.numerator,
        "n_ref": counts.denominator,
        "n_sub": counts.substitutions,
        "n_del": counts.deletions,
        "n_ins": counts.insertions,
        "hf_wer": previous["wer"],
        "hf_n_err": previous["n_err"],
        "hf_n_ref": previous["n_ref"],
    }


def measure_openasr_en_wer(hyp_text, ground_truth):
    """Measure short- and long-form English WER with the pinned upstream scorer."""
    from kaldialign import edit_distance

    ref_words = _english_eval_normalizer(ground_truth.strip()).split()
    hyp_words = _english_eval_normalizer(hyp_text.strip()).split()
    if ref_words == "ignore time segment in scoring".split():
        ref_words = []
    result = (
        edit_distance(ref_words, hyp_words, merge_compounds=True)
        if ref_words
        else dict.fromkeys(("total", "ins", "del", "sub"), 0)
    )
    n_ref = len(ref_words)
    return {
        "wer": result["total"] / n_ref if n_ref else 0.0,
        "n_err": result["total"],
        "n_ref": n_ref,
        "n_ins": result["ins"],
        "n_del": result["del"],
        "n_sub": result["sub"],
        "normalized_ref": " ".join(ref_words),
        "normalized_hyp": " ".join(hyp_words),
    }


def measure_openasr_oiwer(hyp_text, lattice, lang):
    """Measure Hindi lattice OIWER using the same counts as MoE's OIWerScorer."""
    if (
        not isinstance(lattice, list)
        or not lattice
        or any(
            not isinstance(variants, list) or not variants or any(not isinstance(variant, str) for variant in variants)
            for variants in lattice
        )
    ):
        raise ValueError("OIWER requires extra_info['lattice'] to be a non-empty list of non-empty lists of strings.")
    if lang not in ("hi", "hi_in", "hi-in"):
        raise ValueError(f"OpenASR lattice OIWER is only configured for Hindi, got language: {lang!r}")

    try:
        from voi_oiwer import oiwer
    except ImportError as exc:
        raise ImportError("Install voi-oiwer==0.1.4 to evaluate OpenASR Hindi lattice references.") from exc

    result = oiwer(hypothesis=hyp_text, reference_lists=lattice, input_language="hindi")
    n_err = sum(result[4])
    n_ref = result[5]
    return {"wer": n_err / n_ref if n_ref else 0.0, "n_err": n_err, "n_ref": n_ref}


# en-US fillers that SpeechInsights drops before counting empty-reference insertions.
# Derived from the MoE FSD SpeechInsights results (sr_en-US_lid1/lid2, seed and V4A):
# with these rules the SI SER is reproduced for every utterance.
SI_EMPTY_FILLERS = frozenset(
    "aah ach ah ahh ahhh eee eh ha hee hm hmm hmmm huh hum hä mhm mm mm-hmm mm-mm uh um yeah äh".split()
)


def _si_tokens(text):
    # SI strips punctuation/symbols but keeps "*" as a word; "-" and "'" only bind word pieces.
    text = "".join(" " if unicodedata.category(c)[0] in "PSZ" and c not in "-'*" else c for c in text)
    tokens = (t.strip("-'").lower() for t in text.replace("*", " * ").split())
    return [t for t in tokens if t]


def si_empty(text):
    """Return True when SpeechInsights would count ``text`` as no insertion on an empty reference."""
    tokens = _si_tokens(text)
    if len(tokens) > 1 and all(t == "ha" for t in tokens):
        return False  # a lone "Ha!" is a filler, but repeated "ha ha" is scored as an insertion
    return all(t in SI_EMPTY_FILLERS for t in tokens)


def non_speech_eval(solution_str: str | list[str], ground_truth, **kwargs):
    """Evaluate non-speech audio by requiring an empty cleaned hypothesis.

    With ``si_empty=True`` an output counts as empty the way SpeechInsights scores it
    (punctuation-only or en-US filler-only output, see ``si_empty``), matching the MoE SER.
    """
    hyp_text = get_hyp_text(solution_str, version=kwargs.get("version"))
    if kwargs.get("si_empty", False):
        n_err = int(not si_empty(hyp_text))
    else:
        n_err = int(bool(hyp_text.strip()))
    return {
        "score": 1.0 - n_err,
        "wer": float(n_err),
        "n_err": n_err,
        "n_ref": 1,
    }


def foreign_language_eval(solution_str: str | list[str], ground_truth=None, **kwargs):
    """Accept empty text or a foreign-language marker as a correct response."""
    task_outputs = parse_response_outputs("" if solution_str is None else solution_str, version=kwargs.get("version"))
    marker = re.compile(r"</?foreign_language>", re.IGNORECASE)
    accuracy = int(all(not (text := get_asr_text(output)).strip() or marker.search(text) for output in task_outputs))
    return {
        "score": float(accuracy),
        "n_err": 1 - accuracy,
        "n_ref": 1,
    }


def openasr_eval(solution_str: str | list[str], ground_truth, **kwargs):
    """Evaluate a response using OpenASR normalization and compound-aware WER."""
    from recipe.phimm.utils.open_asr_normalizer.eval_utils import measure_wer

    extra_info = kwargs.get("extra_info") or {}
    tgt_lang = extra_info.get("language", kwargs.get("language", "English")).lower().strip()
    # The pinned supplementary snapshots use their own MOE-compatible scorer.
    # Keep established rows on the existing normalization path.
    if extra_info.get("source_revision") in {
        "2a6022fd57eea78ca23a54ec4325644fe248edd6",
        "c61c0927f63e14b2a4406db505109926438d838e",
        "7ce7b7e4573abf85ca3c5b099839ab550e727ae5",
        "4ff2b1e95b0c968ddca586f716305360fe25dad7",
        # Vietnamese rows re-pinned to hf-audio; same parquets as c61c0927.
        "fe1a37252229ee76ae742d62657bd13be1671ad3",
    }:
        from recipe.phimm.reward.openasr_expansion import openasr_expansion_eval

        return openasr_expansion_eval(solution_str, ground_truth, **kwargs)
    hyp_text = get_hyp_text(solution_str, version=kwargs.get("version"))
    result = measure_wer(
        hyp_text,
        ground_truth,
        lang=get_language_code(tgt_lang),
        merge_compounds=kwargs.get("merge_compounds", True),
    )

    return {
        "score": 1.0 - result["wer"],
        "wer": result["wer"],
        "n_err": result["n_err"],
        "n_ref": result["n_ref"],
    }


def openasr_hi_in_eval(solution_str: str | list[str], ground_truth, **kwargs):
    """Evaluate Monsoon Hindi against its lattice with OIWER."""
    extra_info = kwargs.get("extra_info") or {}
    tgt_lang = extra_info.get("language", kwargs.get("language", "Hindi")).lower().strip()
    hyp_text = get_hyp_text(solution_str, version=kwargs.get("version"))
    result = measure_openasr_oiwer(hyp_text, extra_info.get("lattice"), get_language_code(tgt_lang))
    return {
        "score": 1.0 - result["wer"],
        "wer": result["wer"],
        "n_err": result["n_err"],
        "n_ref": result["n_ref"],
        # The leaderboard scores Hindi with the same voi_oiwer counts (lb_p_err).
        "lb_n_err": result["n_err"],
        "lb_n_ref": result["n_ref"],
    }


def openasr_en_eval(solution_str: str | list[str], ground_truth, **kwargs):
    """Return upstream English WER and the existing keyword error counts."""
    from recipe.phimm.reward.asr_measure import compute_kw_score

    extra_info = kwargs.get("extra_info") or {}
    hyp_text = get_hyp_text(solution_str, version=kwargs.get("version"))
    result = measure_openasr_en_wer(hyp_text, ground_truth)
    keyword_result = compute_kw_score(
        ground_truth,
        hyp_text,
        keywords=[_english_eval_normalizer(word) for word in extra_info.get("keywords") or []],
        text_norm="identity",
        tgt_lang="english",
        include_char=False,
        normalized_pair=(result["normalized_ref"], result["normalized_hyp"]),
    )
    return {
        "score": 1.0 - result["wer"],
        "wer": result["wer"],
        "n_err": result["n_err"],
        "n_ref": result["n_ref"],
        "nb_err": keyword_result["kw_nerr"],
        "nb_ref": keyword_result["kw_nref"],
        "word_kw": keyword_result["word_kw"],
        "keyword": keyword_result["keyword"],
    }
