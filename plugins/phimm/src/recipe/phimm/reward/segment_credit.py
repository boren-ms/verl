"""Attribute a parent-level ASR alignment to independently decoded segments.

Multi-segment training normally shares one parent reward across all k segment
responses. This module aligns the concatenated segment outputs to the parent
reference once and assigns every edit to the segment that produced it, so each
segment can be rewarded with its own ``1 - err_i / max(ref_i, 1)`` measures.

Attribution rules (no segment-level references are needed):

* matches, substitutions and insertions belong to the segment of their
  hypothesis unit;
* a deletion run lying inside one segment's output belongs to that segment;
* a deletion run lying at a segment boundary is ambiguous.  ``adjacent`` (the
  default) charges it, both error and reference units, to every segment from
  the left neighbour to the right neighbour inclusive, which includes empty
  segments in between; leading and trailing runs extend to the first and last
  segments.  ``left`` charges it only to the left neighbour (the first segment
  before any output), as in the original proposal.  ``left`` lets an empty
  segment, or one that drops its first words, score a perfect reward, so it is
  kept for analysis only.

Hypothesis text is normalized per segment, so normalizations that span a
boundary may make the summed counts differ slightly from the parent alignment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from difflib import SequenceMatcher

from recipe.phimm.reward.asr_measure import _keyword_indices, _parse_response, reduce_scores
from recipe.phimm.reward.asr_metrics import ErrorCounts, _split_units, normalize_text
from recipe.phimm.reward.asr_response import get_hyp_text
from recipe.phimm.reward.asr_vote import _parse_reduction, compute_measure_vote

DELETION_MODES = ("adjacent", "left")
# Lexical measures: (unit, error weights). ``word_kw`` divides attributed keyword
# errors by the segment's attributed reference words, like the parent measure.
LEXICAL_MEASURES = {
    "char": ("char", {}),
    "char_del": ("char", {"sub": 0.0, "ins": 0.0}),
    "char_ins": ("char", {"sub": 0.0, "del": 0.0}),
    "word": ("word", {}),
    "word_del": ("word", {"sub": 0.0, "ins": 0.0}),
    "word_ins": ("word", {"sub": 0.0, "del": 0.0}),
    "word_kw": ("word", None),
}
# Per-response checks: the parent already averages them over segments.
RESPONSE_MEASURES = frozenset({"lang", "fmt", "fixed"})
SEGMENT_MEASURES = frozenset(LEXICAL_MEASURES) | RESPONSE_MEASURES


@dataclass
class SegmentCounts(ErrorCounts):
    """Attributed edit counts plus keyword errors (sub/del of reference keywords, inserted keywords)."""

    n_kw: int = 0


def _language(kwargs):
    return (kwargs.get("extra_info") or {}).get("language", kwargs.get("language", "English")).lower().strip()


def _keywords(kwargs, lang):
    norm = kwargs.get("text_norm")
    keywords = (kwargs.get("extra_info") or {}).get("keywords") or ()
    return [
        words for keyword in keywords if keyword and (words := normalize_text(keyword, name=norm, lang=lang).split())
    ]


def segment_counts(texts, ground_truth, *, unit="word", deletion="adjacent", **kwargs) -> list[SegmentCounts]:
    """Return one SegmentCounts per segment response from a single parent alignment."""
    if deletion not in DELETION_MODES:
        raise ValueError(f"Unsupported segment deletion attribution {deletion!r}; expected one of {DELETION_MODES}")
    if not isinstance(texts, list) or not texts:
        raise ValueError("Segment attribution requires a nonempty list of segment responses")
    if kwargs.get("compound_norm", False):
        raise ValueError("Segment attribution does not support compound_norm")
    lang = _language(kwargs)
    norm = kwargs.get("text_norm")
    version = kwargs.get("version")
    ref_units = _split_units(normalize_text(ground_truth or "", name=norm, lang=lang), unit=unit)
    hyp_units, owner = [], []
    for index, text in enumerate(texts):
        units = _split_units(normalize_text(get_hyp_text(text, version=version), name=norm, lang=lang), unit=unit)
        hyp_units.extend(units)
        owner.extend([index] * len(units))
    keywords = _keywords(kwargs, lang) if unit == "word" else []
    ref_kw = _keyword_indices(ref_units, keywords)
    hyp_kw = _keyword_indices(hyp_units, keywords)

    k = len(texts)
    counts = [SegmentCounts() for _ in range(k)]

    def deletion_targets(j):
        # Deleted reference units sit between hypothesis units j - 1 and j.
        left = owner[j - 1] if j > 0 else 0
        if deletion == "left":
            return (left,)
        right = owner[j] if j < len(owner) else k - 1
        return range(left, right + 1)

    def delete(j, i1, i2):
        n_kw = sum(i in ref_kw for i in range(i1, i2))
        for index in deletion_targets(j):
            counts[index].n_del += i2 - i1
            counts[index].n_kw += n_kw

    def insert(j1, j2):
        for j in range(j1, j2):
            counts[owner[j]].n_ins += 1
            counts[owner[j]].n_kw += j in hyp_kw

    alignment = SequenceMatcher(a=ref_units, b=hyp_units, autojunk=False)
    for tag, i1, i2, j1, j2 in alignment.get_opcodes():
        if tag == "equal":
            for j in range(j1, j2):
                counts[owner[j]].n_hit += 1
        elif tag == "insert":
            insert(j1, j2)
        elif tag == "delete":
            delete(j1, i1, i2)
        elif tag == "replace":
            n_sub = min(i2 - i1, j2 - j1)
            for t in range(n_sub):
                counts[owner[j1 + t]].n_sub += 1
                counts[owner[j1 + t]].n_kw += i1 + t in ref_kw
            insert(j1 + n_sub, j2)
            if i2 - i1 > n_sub:
                delete(j2, i1 + n_sub, i2)
    return counts


def segment_measures(texts, ground_truth, *, measures, deletion="adjacent", acc_clip=(-1.0, 1.0), **kwargs):
    """Return per-segment values for asr_vote measures, plus word-count diagnostics.

    Lexical accuracies are ``1 - weighted_err_i / max(ref_i, 1)`` clipped to
    ``acc_clip``; ``lang``/``fmt`` are checked on each segment's own response.
    A measure configured with ``score: err`` is reported as ``accuracy - 1``,
    as asr_vote does.
    """
    unknown = set(measures) - SEGMENT_MEASURES
    if unknown:
        raise ValueError(f"Segment reward does not support measures: {', '.join(sorted(unknown))}")
    low, high = (float(value) for value in acc_clip)
    units = {LEXICAL_MEASURES[name][0] for name in measures if name in LEXICAL_MEASURES} | {"word"}
    counts = {unit: segment_counts(texts, ground_truth, unit=unit, deletion=deletion, **kwargs) for unit in units}
    checks = sorted(set(measures) & RESPONSE_MEASURES)
    results = []
    for index, text in enumerate(texts):
        words = counts["word"][index]
        result = {"n_ref": words.n_ref, "n_err": words.n_err, "n_del": words.n_del, "n_ins": words.n_ins}
        if checks:
            parsed = _parse_response([text], ground_truth, requested=set(checks), **kwargs)
            result.update({name: parsed[name] for name in checks})
        for name in measures:
            if name in LEXICAL_MEASURES:
                unit, betas = LEXICAL_MEASURES[name]
                unit_counts = counts[unit][index]
                if betas is None:
                    accuracy = 1.0 - unit_counts.n_kw / max(unit_counts.n_ref, 1)
                else:
                    accuracy = unit_counts.accuracy(**betas)
                result[name] = min(max(accuracy, low), high)
            if ((measures[name] or {}).get("score", "acc")) == "err":
                result[name] -= 1.0
        results.append(result)
    return results


def segment_vote_scores(texts, ground_truth, greedy_segments, *, deletion="adjacent", acc_clip=(-1.0, 1.0), **kwargs):
    """Score every segment with asr_vote's delta rule against its greedy segment.

    ``kwargs`` are the asr_vote reward kwargs (``measures``, ``reduce``, text
    options) plus ``extra_info``. ``greedy_segments`` holds
    :func:`segment_measures` for the greedy decode of the same segments. Votes
    use the configured per-measure delta, beta and clip and the shared
    reduction, exactly as the parent asr_vote reward does.
    """
    if len(greedy_segments) != len(texts):
        raise ValueError(f"Greedy baseline has {len(greedy_segments)} segments; sampled response has {len(texts)}")
    kwargs = dict(kwargs)
    measures = kwargs.pop("measures", None) or {}
    sampled = segment_measures(texts, ground_truth, measures=measures, deletion=deletion, acc_clip=acc_clip, **kwargs)
    reduction = _parse_reduction(kwargs.get("reduce", "mean"))
    scores = []
    for current, baseline in zip(sampled, greedy_segments, strict=True):
        votes = [compute_measure_vote(name, current[name], baseline[name], cfg)[0] for name, cfg in measures.items()]
        score = reduce_scores(votes, **(kwargs | reduction))
        if not math.isfinite(score):
            raise ValueError("Segment reward produced a nonfinite score")
        scores.append(score)
    return scores, sampled
