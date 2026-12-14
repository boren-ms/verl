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

``asr.segment_credit.junction: true`` gives boundary words a signal of their own. For
each cut crossed by a boundary word, a window joins the boundary words of both sides
(plus two core reference words on each side as anchors) and, on the hypothesis side,
the units ``core_texts`` dropped at the end of segment ``i`` and the start of segment
``i + 1`` (plus two core hypothesis units on each side). The lexical measures of the
scorer vote the sampled window against the greedy window, ``j_c = r_c - g_c``, and
each of the two segments adds ``0.5 * j_c``. A boundary word transcribed by either
segment is not penalized; dropping it in both or writing it in both is.

``asr.segment_credit.reward: local`` drops the shared reward instead: segment ``i``
gets only ``beta * local_i`` with a zero ReMax baseline, since ``local_i`` is already
relative to the greedy segment. Rows without valid segment references fall back to
the shared reward ``R`` against the prompt-level baseline. Boundary words then carry
no reward signal at all.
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


CREDIT_REWARDS = ("additive", "local")


def credit_reward(config) -> str:
    """Return how local credit enters a segment reward: ``additive`` (R + beta * local_i) or ``local``."""
    options = (config.get("asr") or {}).get("segment_credit") or {}
    reward = options.get("reward", "additive")
    if reward not in CREDIT_REWARDS:
        raise ValueError(f"asr.segment_credit.reward must be one of {', '.join(CREDIT_REWARDS)}, got {reward!r}")
    return reward


def credit_junction(config) -> bool:
    """Whether each cut crossed by a boundary word adds a junction term to its two segments."""
    options = (config.get("asr") or {}).get("segment_credit") or {}
    return bool(options.get("junction", False))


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


def _edge_alignment(hyp_text: str, target):
    """Align hypothesis units to ref_i and mark those attributable to boundary words.

    Returns (ref_spans, hyp_spans, aligned, drop, side): ``aligned[j]`` is the reference
    unit index of hypothesis unit ``j`` or None, ``drop[j]`` marks it for removal from
    local scoring, and ``side[j]`` is "lead"/"trail" for unaligned units dropped by the
    open-edge allowance of the previous/next cut.
    """
    ref, mask = target["ref"], target["mask"]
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
    side = [None] * len(hyp_units)
    core = [j for j, index in enumerate(aligned) if index is not None and not mask[index]]
    if target["lead"]:
        first = core[0] if core else len(hyp_units)
        budget = target["lead"] + 1
        for j in range(first):
            if aligned[j] is None and budget > 0:
                drop[j] = True
                side[j] = "lead"
                budget -= 1
    if target["trail"]:
        last = core[-1] if core else -1
        budget = target["trail"] + 1
        for j in range(len(hyp_units) - 1, last, -1):
            if aligned[j] is None and budget > 0:
                drop[j] = True
                side[j] = "trail"
                budget -= 1
    return ref_spans, hyp_spans, aligned, drop, side


def core_texts(hyp_text: str, target) -> tuple[str, str, int]:
    """Drop boundary words from ref_i and the hypothesis tokens attributable to them.

    Returns (core hypothesis, core reference, number of dropped hypothesis tokens).
    Without boundary words or crossed cuts both texts are returned unchanged.
    """
    ref, mask = target["ref"], target["mask"]
    if not any(mask) and not target["lead"] and not target["trail"]:
        return hyp_text, ref, 0
    ref_spans, hyp_spans, _, drop, _ = _edge_alignment(hyp_text, target)
    core_hyp = _remove(hyp_text, [span for span, flag in zip(hyp_spans, drop, strict=True) if flag])
    core_ref = _remove(ref, [span for span, flag in zip(ref_spans, mask, strict=True) if flag])
    if not target["character_mode"]:
        core_hyp, core_ref = " ".join(core_hyp.split()), " ".join(core_ref.split())
    return core_hyp, core_ref, sum(drop)


# Reference/hypothesis anchor units kept on each side of a junction window.
JUNCTION_ANCHORS = 2


def _boundary_side(index, n_units, target):
    """Which cut a boundary unit of this segment crosses: "lead" (previous) or "trail" (next)."""
    if not target["trail"]:
        return "lead"
    if not target["lead"]:
        return "trail"
    # A middle segment: a crossing unit sits at whichever edge it is nearer to.
    return "lead" if index < (n_units - 1) / 2 else "trail"


def segment_edges(hyp_text: str, target) -> dict:
    """Reference and hypothesis units at both edges of one segment, for junction windows.

    ``lead``/``trail`` hold the boundary units next to the previous/next cut: reference
    boundary words and the hypothesis units ``core_texts`` dropped for them, each with
    ``JUNCTION_ANCHORS`` adjacent core units on the inner side.
    """
    ref, mask = target["ref"], target["mask"]
    ref_spans, hyp_spans, aligned, drop, side = _edge_alignment(hyp_text, target)
    ref_units = [ref[a:b] for a, b in ref_spans]
    hyp_units = [hyp_text[a:b] for a, b in hyp_spans]
    ref_side = [_boundary_side(k, len(ref_units), target) if flag else None for k, flag in enumerate(mask)]
    hyp_side = [
        side[j] or (ref_side[aligned[j]] if flag and aligned[j] is not None else None) for j, flag in enumerate(drop)
    ]
    ref_core = [k for k, flag in enumerate(mask) if not flag]
    hyp_core = [j for j, index in enumerate(aligned) if index is not None and not mask[index]]

    def edge(name, units, sides, core):
        boundary = [k for k, value in enumerate(sides) if value == name]
        if name == "trail":
            limit = boundary[0] if boundary else len(units)
            anchors = [k for k in core if k < limit][-JUNCTION_ANCHORS:]
        else:
            limit = boundary[-1] if boundary else -1
            anchors = [k for k in core if k > limit][:JUNCTION_ANCHORS]
        return [units[k] for k in anchors], [units[k] for k in boundary]

    edges = {}
    for name in ("lead", "trail"):
        ref_anchor, ref_boundary = edge(name, ref_units, ref_side, ref_core)
        hyp_anchor, hyp_boundary = edge(name, hyp_units, hyp_side, hyp_core)
        edges[name] = {
            "ref_anchor": ref_anchor,
            "ref_boundary": ref_boundary,
            "hyp_anchor": hyp_anchor,
            "hyp_boundary": hyp_boundary,
        }
    return edges


def junction_texts(left: dict, right: dict, character_mode: bool) -> tuple[str, str]:
    """Hypothesis and reference text of the window across one cut, from the two segments' edges."""
    trail, lead = left["trail"], right["lead"]
    hyp = trail["hyp_anchor"] + trail["hyp_boundary"] + lead["hyp_boundary"] + lead["hyp_anchor"]
    ref = trail["ref_anchor"] + trail["ref_boundary"] + lead["ref_boundary"] + lead["ref_anchor"]
    joiner = "" if character_mode else " "
    return joiner.join(hyp), joiner.join(ref)


def lexical_kwargs(reward_kwargs) -> dict:
    """Scorer kwargs restricted to lexical measures.

    Language and format are absolute per-response checks already scored per segment;
    a junction window is a text fragment, so only lexical accuracy is voted there.
    """
    measures = reward_kwargs.get("measures") or {}
    return {**reward_kwargs, "measures": {k: v for k, v in measures.items() if k not in RESPONSE_MEASURES}}


def junction_measures(texts, targets, reward_kwargs, extra_info) -> list:
    """Lexical measures of the window across each cut crossed by a boundary word, else None."""
    kwargs = {**lexical_kwargs(reward_kwargs), "extra_info": dict(extra_info or {})}
    measures = kwargs["measures"]
    version = reward_kwargs.get("version")
    edges = [
        segment_edges(get_hyp_text(text, version=version), target) for text, target in zip(texts, targets, strict=True)
    ]
    results = []
    for index in range(len(targets) - 1):
        if not targets[index]["trail"] or not measures:
            results.append(None)
            continue
        hyp, ref = junction_texts(edges[index], edges[index + 1], targets[index]["character_mode"])
        parsed = _parse_response(hyp, ground_truth=ref, requested=set(measures), **kwargs)
        results.append(select_measure_scores(parsed, measures))
    return results


def junction_credit(sampled: dict, greedy: dict, reward_kwargs) -> float:
    """Vote one junction window's sampled lexical measures against greedy (``r_c - g_c``)."""
    return float(vote_score(sampled, greedy, **lexical_kwargs(reward_kwargs))["score"])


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
