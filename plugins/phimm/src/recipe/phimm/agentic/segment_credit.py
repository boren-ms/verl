"""Per-segment local credit added to the shared multi-segment ASR reward.

A multi-segment trajectory normally gives every segment the same outcome
reward ``R``. With ``asr.segment_credit.beta > 0`` each segment instead gets
``R + beta * local_i``. ``local_i`` is the configured ``asr_vote`` scorer applied
to segment ``i`` alone: the sampled segment hypothesis is scored against its
own reference ``ref_i`` and voted against the greedy baseline's hypothesis for
the same segment, i.e. per measure ``r_i - g_i`` with the scorer's weights,
clipping and reduction.

Boundary words (aligned across a cut) are excluded from local scoring. They
remain only in the shared reward. Hypothesis tokens aligned to them are dropped,
and at a cut crossed by a boundary word up to ``crossing + 1`` unaligned
hypothesis tokens next to that cut are dropped too, since a neighbouring segment
may legitimately transcribe that word.

Rows without valid segment references keep ``local_i = 0`` (``beta`` is ignored).
"""

from __future__ import annotations

import math
from difflib import SequenceMatcher

from recipe.phimm.reward.asr_measure import ALL_MEASURES, _parse_response
from recipe.phimm.reward.asr_response import get_hyp_text
from recipe.phimm.reward.asr_vote import select_measure_scores, vote_score

CHARACTER_LANGUAGE_KEYS = frozenset({"zh", "chinese", "yue", "cantonese", "ja", "japanese"})
RESPONSE_MEASURES = frozenset({"lang", "fmt"})
# Composite measures mix lexical accuracy with response-header checks; scoring them on
# boundary-filtered core text would drop the headers, so per-segment credit rejects them.
COMPOSITE_MEASURES = frozenset({"char_lang", "word_lang", "word_fmt"})
SUPPORTED_SCORER = "recipe/phimm/reward/asr_vote.py"


def credit_beta(config) -> float:
    """Return the configured local-credit weight, or 0 when disabled."""
    options = (config.get("asr") or {}).get("segment_credit") or {}
    if not options.get("enable", False):
        return 0.0
    beta = float(options.get("beta", 0.0))
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("asr.segment_credit.beta must be a finite non-negative number")
    return beta


def is_character_language(language) -> bool:
    return str(language or "").strip().lower() in CHARACTER_LANGUAGE_KEYS


def reference_units(text: str, character_mode: bool) -> list[tuple[int, int]]:
    """Return [start, end) spans of whitespace words, or of non-space characters."""
    if character_mode:
        return [(i, i + 1) for i, ch in enumerate(text) if not ch.isspace()]
    spans, start = [], None
    for i, ch in enumerate(text):
        if ch.isspace():
            if start is not None:
                spans.append((start, i))
                start = None
        elif start is None:
            start = i
    if start is not None:
        spans.append((start, len(text)))
    return spans


def segment_targets(extra_info, n_segments):
    """Validate stored segment references; return per-segment targets or None (no local credit)."""
    info = extra_info or {}
    refs = info.get("segment_reference_texts")
    masks = info.get("boundary_word_mask")
    crossings = info.get("segment_cut_crossing")
    if n_segments < 2 or refs is None or masks is None or crossings is None:
        return None
    if (
        len(refs) != n_segments
        or len(masks) != n_segments
        or len(crossings) != n_segments - 1
        or any(not isinstance(ref, str) for ref in refs)
        or any(isinstance(c, bool) or not isinstance(c, int) or c < 0 for c in crossings)
    ):
        return None
    character_mode = is_character_language(info.get("language"))
    targets = []
    for index, (ref, mask) in enumerate(zip(refs, masks, strict=True)):
        mask = [bool(flag) for flag in mask]
        if len(mask) != len(reference_units(ref, character_mode)):
            return None
        targets.append(
            {
                "ref": ref,
                "mask": mask,
                "lead": crossings[index - 1] if index > 0 else 0,
                "trail": crossings[index] if index < n_segments - 1 else 0,
                "character_mode": character_mode,
            }
        )
    return targets


def _remove(text, spans):
    """Delete [start, end) spans from text, collapsing whitespace left behind in word mode."""
    if not spans:
        return text
    pieces, cursor = [], 0
    for start, end in sorted(spans):
        pieces.append(text[cursor:start])
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces)


def core_texts(hyp_text: str, target) -> tuple[str, str, int]:
    """Drop boundary words from ref_i and the hypothesis tokens attributable to them.

    Returns (core hypothesis, core reference, number of dropped hypothesis tokens).
    Without boundary words or crossed cuts both texts are returned unchanged.
    """
    ref, mask = target["ref"], target["mask"]
    if not any(mask) and not target["lead"] and not target["trail"]:
        return hyp_text, ref, 0
    character_mode = target["character_mode"]
    ref_spans = reference_units(ref, character_mode)
    hyp_spans = reference_units(hyp_text, character_mode)
    ref_units = [ref[a:b] for a, b in ref_spans]
    hyp_units = [hyp_text[a:b] for a, b in hyp_spans]
    aligned = [None] * len(hyp_units)
    for tag, i1, i2, j1, j2 in SequenceMatcher(a=ref_units, b=hyp_units, autojunk=False).get_opcodes():
        if tag in ("equal", "replace"):
            # Pair units one-to-one; excess hypothesis units in a longer replace block stay
            # unaligned, so only the bounded open-edge allowance below can forgive them.
            for k in range(min(j2 - j1, i2 - i1)):
                aligned[j1 + k] = i1 + k
    drop = [index is not None and mask[index] for index in aligned]
    core = [j for j, index in enumerate(aligned) if index is not None and not mask[index]]
    if target["lead"]:
        first = core[0] if core else len(hyp_units)
        budget = target["lead"] + 1
        for j in range(first):
            if aligned[j] is None and budget > 0:
                drop[j] = True
                budget -= 1
    if target["trail"]:
        last = core[-1] if core else -1
        budget = target["trail"] + 1
        for j in range(len(hyp_units) - 1, last, -1):
            if aligned[j] is None and budget > 0:
                drop[j] = True
                budget -= 1
    core_hyp = _remove(hyp_text, [span for span, flag in zip(hyp_spans, drop, strict=True) if flag])
    core_ref = _remove(ref, [span for span, flag in zip(ref_spans, mask, strict=True) if flag])
    if not character_mode:
        core_hyp, core_ref = " ".join(core_hyp.split()), " ".join(core_ref.split())
    return core_hyp, core_ref, sum(drop)


def segment_measures(response: str, target, reward_kwargs, extra_info) -> dict:
    """Configured measures for one segment response against its own (core) reference."""
    measures = reward_kwargs.get("measures") or {}
    unknown = set(measures) - ALL_MEASURES
    if unknown:
        raise ValueError(f"Unsupported ASR vote measures: {', '.join(sorted(unknown))}.")
    composite = set(measures) & COMPOSITE_MEASURES
    if composite:
        raise ValueError(f"Segment credit does not support composite measures: {', '.join(sorted(composite))}.")
    kwargs = {**reward_kwargs, "extra_info": dict(extra_info or {})}
    lexical = set(measures) - RESPONSE_MEASURES
    core_hyp, core_ref, dropped = core_texts(get_hyp_text(response, version=kwargs.get("version")), target)
    if dropped or core_ref != target["ref"]:
        parsed = _parse_response(core_hyp, ground_truth=core_ref, requested=lexical, **kwargs) if lexical else {}
        if set(measures) & RESPONSE_MEASURES:
            parsed.update(
                {
                    key: value
                    for key, value in _parse_response(
                        response, ground_truth=target["ref"], requested=set(measures) & RESPONSE_MEASURES, **kwargs
                    ).items()
                    if key in RESPONSE_MEASURES
                }
            )
    else:
        parsed = _parse_response(response, ground_truth=target["ref"], requested=set(measures), **kwargs)
    return select_measure_scores(parsed, measures)


def local_credit(sampled: dict, greedy: dict, reward_kwargs) -> float:
    """Vote one segment's sampled measures against its greedy measures (``r_i - g_i``)."""
    return float(vote_score(sampled, greedy, **reward_kwargs)["score"])
