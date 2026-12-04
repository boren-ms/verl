"""Word accuracy at internal boundaries of ordered ASR segment responses."""

from __future__ import annotations

from jiwer import process_words

from recipe.phimm.reward.asr_metrics import normalize_text


def _map_segment_words(segments: list[list[str]], words: list[str]) -> list[list[int]]:
    """Map segment words to joint normalized word indices, preserving empty segments.

    Joint normalization can merge words across a cut: "twenty" / "one"
    becomes "21". A merged word belongs to both contributing segments.
    """
    separate_words = [word for segment in segments for word in segment]
    owners = [index for index, segment in enumerate(segments) for _ in segment]
    segment_indices = [set() for _ in segments]
    projection = process_words(" ".join(separate_words), " ".join(words))
    for chunk in projection.alignments[0]:
        if chunk.type == "equal":
            for source, target in zip(
                range(chunk.ref_start_idx, chunk.ref_end_idx),
                range(chunk.hyp_start_idx, chunk.hyp_end_idx),
                strict=True,
            ):
                segment_indices[owners[source]].add(target)
        else:
            affected = owners[chunk.ref_start_idx : chunk.ref_end_idx]
            if not affected:
                affected = owners[max(0, chunk.ref_start_idx - 1) : chunk.ref_start_idx + 1]
            targets = range(chunk.hyp_start_idx, chunk.hyp_end_idx)
            if not targets and words:
                targets = [min(chunk.hyp_start_idx, len(words) - 1)]
            for owner in set(affected):
                segment_indices[owner].update(targets)
    return [sorted(indices) if segment else [] for segment, indices in zip(segments, segment_indices, strict=True)]


def _align_word_matches(reference: str, words: list[str]) -> tuple[list[bool], set[int]]:
    """Mark matching hypothesis words and reference deletion gaps using jiwer."""
    alignment = process_words(reference, " ".join(words))
    matches = [False] * len(words)
    deletion_gaps = set()
    for chunk in alignment.alignments[0]:
        if chunk.type == "equal":
            matches[chunk.hyp_start_idx : chunk.hyp_end_idx] = [True] * (chunk.hyp_end_idx - chunk.hyp_start_idx)
        elif chunk.type == "delete":
            deletion_gaps.add(chunk.hyp_start_idx)
    return matches, deletion_gaps


def _boundary_is_correct(
    left_indices: list[int],
    right_indices: list[int],
    matches: list[bool],
    deletion_gaps: set[int],
    window: int,
) -> bool:
    """Check adjacent segment edges for word edits, including deletion gaps at both ends."""
    if not left_indices or not right_indices:
        return False
    left_window = left_indices[-window:]
    right_window = right_indices[:window]
    start, end = left_window[0], right_window[-1] + 1
    return all(matches[start:end]) and not any(start <= gap <= end for gap in deletion_gaps)


def compute_boundary_acc(
    segment_texts: list[str], reference: str, *, window=2, text_norm=None, language="english"
) -> float:
    """Return the fraction of internal boundaries with no nearby word errors.

    Normalize and align the joint hypothesis to the full reference, preserving
    segment ownership through normalization. Inspect up to ``window`` words at
    each adjacent segment edge. Substitutions, insertions, and deletions at any
    gap in this inclusive window make a boundary incorrect, counted once.
    Empty adjacent segments are incorrect; one segment has no internal boundary
    and scores 1. Punctuation/case follow the configured ASR normalizer.
    Alignment ties use jiwer's deterministic alignment. The result is in [0, 1].
    """
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError("boundary_window must be a positive integer")
    if not segment_texts:
        raise ValueError("Boundary scoring requires at least one segment")
    if len(segment_texts) == 1:
        return 1.0

    segments = [normalize_text(text, name=text_norm, lang=language).split() for text in segment_texts]
    words = normalize_text(" ".join(segment_texts), name=text_norm, lang=language).split()
    reference = normalize_text(reference, name=text_norm, lang=language)
    segment_indices = _map_segment_words(segments, words)
    matches, deletion_gaps = _align_word_matches(reference, words)
    correct_boundaries = sum(
        _boundary_is_correct(left, right, matches, deletion_gaps, window)
        for left, right in zip(segment_indices, segment_indices[1:], strict=False)
    )
    return correct_boundaries / (len(segment_texts) - 1)
