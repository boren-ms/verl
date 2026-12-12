"""RL-style recording DER / WER / WDER (the DavidAI "RL scorer").

* ``measure_der``: exact NIST DER, zero collar, overlap included, optimal
  one-to-one speaker mapping; speaker-seconds.
* ``measure_wder``: speaker errors over Levenshtein-aligned word pairs
  (substitutions included, insertions/deletions excluded).
* ``diarization_reward``: the RL validation metric bundle for one native
  VibeVoice response (invalid output = all-miss DER, empty-hypothesis WER).

Vendored from ``exp/base-model-compare`` (commit ``6316b2ce3``):
``plugins/phimm/src/recipe/phimm/reward/diarization_eval.py`` (``measure_der``,
``measure_wder`` and helpers) and ``plugins/vibevoice_asr/src/vibevoice_asr/reward.py``
(``diarization_reward``). Change: the English normalizer is explicit.
``hf_english`` (default) is ``_HFEnglishTextNormalizer``, which produced the
protocol B0 numbers; ``upstream`` is the open_asr_leaderboard normalizer used by
``measure_openasr_en_wer`` since ``ab6d6ee9``. The two are not comparable.
"""

import math
from collections import Counter, defaultdict
from collections.abc import Mapping

from recipe.phimm.analysis.diar.transcription import NON_SPEECH_TAGS, parse_transcription, transcription_text

# Unintelligible speech remains speech for diarization, as in the paper audit.
NON_SPEECH_EVENTS = NON_SPEECH_TAGS - {"[unintelligible speech]"}
NORMALIZERS = ("hf_english", "upstream")


def english_normalizer(name="hf_english"):
    if name == "hf_english":
        from recipe.phimm.utils.open_asr_normalizer.hf_english_normalizer import _HFEnglishTextNormalizer

        return _HFEnglishTextNormalizer()
    if name == "upstream":
        from recipe.phimm.reward.asr_eval import _english_eval_normalizer

        return _english_eval_normalizer
    raise ValueError(f"unknown English normalizer {name!r}; choose from {NORMALIZERS}")


def english_wer(hypothesis, reference, normalize):
    """Compound-aware kaldialign WER counts with the given normalizer."""
    from kaldialign import edit_distance

    ref = normalize(reference.strip()).split()
    hyp = normalize(hypothesis.strip()).split()
    result = edit_distance(ref, hyp, merge_compounds=True) if ref else {"total": 0}
    return {"wer": result["total"] / len(ref) if ref else 0.0, "n_err": result["total"], "n_ref": len(ref)}


def _assignment(matrix):
    from scipy.optimize import linear_sum_assignment

    if not matrix or not matrix[0]:
        return []
    rows, columns = linear_sum_assignment(matrix, maximize=True)
    return list(zip(rows, columns, strict=True))


def _speaker(item):
    if not isinstance(item, Mapping) or not isinstance(item.get("speaker"), str) or not item["speaker"].strip():
        raise ValueError("Every annotation needs a nonempty string speaker label")
    return item["speaker"]


def _timeline(segments, duration):
    if not isinstance(segments, list):
        raise ValueError("Segments must be a list")
    spans = defaultdict(list)
    for segment in segments:
        speaker = _speaker(segment)
        start = segment.get("start_s", segment.get("start"))
        end = segment.get("end_s", segment.get("end"))
        if any(isinstance(t, bool) or not isinstance(t, int | float) or not math.isfinite(t) for t in (start, end)):
            raise ValueError("Segment timestamps must be finite numbers")
        if start < 0 or end < start:
            raise ValueError("Segment timestamps must be nonnegative and ordered")
        end = min(end, duration) if duration is not None else end
        if end > start:
            spans[speaker].append((start, end))
    timeline = []
    for speaker, intervals in sorted(spans.items()):
        merged = []
        for start, end in sorted(intervals):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        timeline.extend((speaker, start, end) for start, end in merged)
    return timeline


def measure_der(reference, hypothesis, *, evaluation_duration_s=None):
    """Exact NIST DER: zero collar, overlap included, optimal speaker mapping."""
    duration = evaluation_duration_s
    if duration is not None and (
        isinstance(duration, bool)
        or not isinstance(duration, int | float)
        or not math.isfinite(duration)
        or duration <= 0
    ):
        raise ValueError("evaluation_duration_s must be finite and positive")
    timelines = [_timeline(segments, duration) for segments in (reference, hypothesis)]
    speakers = [sorted({speaker for speaker, _, _ in timeline}) for timeline in timelines]
    indices = [{speaker: i for i, speaker in enumerate(labels)} for labels in speakers]
    overlap = [[0.0] * len(speakers[1]) for _ in speakers[0]]
    events = defaultdict(list)
    for side, timeline in enumerate(timelines):
        for speaker, start, end in timeline:
            events[start].append((side, speaker, 1))
            events[end].append((side, speaker, -1))
    active = [set(), set()]
    previous = None
    missed = false_alarm = common = ref_time = 0.0
    for boundary in sorted(events):
        if previous is not None:
            seconds = boundary - previous
            nr, nh = map(len, active)
            ref_time += seconds * nr
            missed += seconds * max(0, nr - nh)
            false_alarm += seconds * max(0, nh - nr)
            common += seconds * min(nr, nh)
            for ref in active[0]:
                for hyp in active[1]:
                    overlap[indices[0][ref]][indices[1][hyp]] += seconds
        for side, speaker, delta in events[boundary]:
            if delta == 1:
                active[side].add(speaker)
            else:
                active[side].remove(speaker)
        previous = boundary
    correct = sum(overlap[i][j] for i, j in _assignment(overlap))
    confusion = max(0.0, common - correct)
    errors = missed + false_alarm + confusion
    return {
        "der": errors / ref_time if ref_time else None,
        "der_n_err": errors,
        "der_n_ref": ref_time,
        "der_n_miss": missed,
        "der_n_fa": false_alarm,
        "der_n_confusion": confusion,
    }


def measure_wder(reference, hypothesis, *, normalize):
    """Speaker errors / aligned word pairs, including substitutions, excluding I/D."""
    from rapidfuzz.distance import Levenshtein

    def tokens(words):
        if not isinstance(words, list):
            raise ValueError("Words must be a list")
        out = []
        for word in words:
            speaker = _speaker(word)
            if not isinstance(word.get("text"), str):
                raise ValueError("Every word needs string text")
            out.extend((token, speaker) for token in normalize(word["text"]).split())
        return out

    ref, hyp = tokens(reference), tokens(hypothesis)
    pairs = Counter()
    for tag, i, end_i, j, end_j in Levenshtein.opcodes([w for w, _ in ref], [w for w, _ in hyp]):
        if tag in {"equal", "replace"}:
            for r, h in zip(ref[i:end_i], hyp[j:end_j], strict=True):
                pairs[r[1], h[1]] += 1
    ref_speakers = sorted({r for r, _ in pairs})
    hyp_speakers = sorted({h for _, h in pairs})
    matrix = [[pairs[r, h] for h in hyp_speakers] for r in ref_speakers]
    aligned = sum(pairs.values())
    errors = aligned - sum(matrix[i][j] for i, j in _assignment(matrix))
    return {"wder": errors / aligned if aligned else None, "wder_n_err": errors, "wder_n_ref": aligned}


def native_prediction(response):
    segments = parse_transcription(response, allow_invalid_event_times=True)
    activity = [
        {"speaker": item["speaker"], "start": item["start_s"], "end": item["end_s"]}
        for item in segments
        if item["text"].strip().lower() not in NON_SPEECH_EVENTS
    ]
    words = [
        {"speaker": item["speaker"], "text": item["text"]}
        for item in segments
        if item["text"].strip().lower() not in NON_SPEECH_TAGS
    ]
    return activity, words, transcription_text(segments)


def diarization_reward(response, ground_truth, *, extra_info, normalize):
    """RL validation metrics for one response; invalid output = all-miss DER, empty WER."""
    duration = extra_info["evaluation_duration_s"]
    reference = extra_info["reference_segments"]
    missed = measure_der(reference, [], evaluation_duration_s=duration)
    reference_words = extra_info.get("reference_words")
    result = {"n_json_valid": 0, "n_json_total": 1}
    try:
        activity, words, hypothesis = native_prediction(response)
        der = measure_der(reference, activity, evaluation_duration_s=duration)
    except (ValueError, TypeError, KeyError, OverflowError):
        der = missed
        hypothesis, words = "", []
        result["invalid_output"] = 1
    else:
        result.update(n_json_valid=1, invalid_output=0)
    result.update(der)
    result.update(english_wer(hypothesis, ground_truth, normalize))
    if reference_words:
        result.update(measure_wder(reference_words, words, normalize=normalize))
    else:
        result.update(wder=None, wder_n_err=0, wder_n_ref=0)
    return result
