"""Convert MOSS-Transcribe-Diarize output to the VibeVoice JSON transcript used by ``meeting_eval``.

MOSS emits ``[start][Sxx]text[end]`` segments (seconds, relative to the audio it
was given). Parsing uses the official streaming parser vendored verbatim in
``transcript_parser.py``; an incomplete trailing segment (e.g. cut by the token
cap) is therefore dropped, exactly as upstream does.

Conversion rules (documented in the base-model-compare report):

* Bracketed/angle-bracketed acoustic-event tags inside the text (``[laughter]``,
  ``<|noise|>``...) are removed. A segment whose text is empty afterwards is an
  event, not speech, and is dropped from both WER and DER.
* Windowed decoding: each window's times are shifted by the window offset and
  its local speakers are renamed ``w{index:03d}_{Sxx}`` (M1, no cross-window
  linking) or mapped through an explicit speaker map (M2).
* The output is a JSON array of ``{"Start", "End", "Speaker", "Content"}``
  objects, identical in schema to VibeVoice-ASR output, so the scorer is
  unchanged.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from ..loop_recovery import RepetitionDetector
from .transcript_parser import parse_transcript

EVENT_TAG_RE = re.compile(r"\[[^\[\]]*\]|<[^<>]*>")
LOOP_SCAN_STEP = 20


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    speaker: str
    text: str


def clean_text(text: str) -> str:
    return " ".join(EVENT_TAG_RE.sub(" ", text).split())


def parse_moss(text: str, *, offset: float = 0.0, speaker_prefix: str = "") -> list[Segment]:
    """Official parse, event-tag removal, time offset and speaker renaming."""
    out = []
    for seg in parse_transcript(text):
        cleaned = clean_text(seg.text)
        if not cleaned:
            continue
        out.append(
            Segment(round(seg.start + offset, 3), round(seg.end + offset, 3), f"{speaker_prefix}{seg.speaker}", cleaned)
        )
    return out


def to_vibevoice_json(segments: list[Segment]) -> str:
    rows = [{"Start": s.start, "End": s.end, "Speaker": s.speaker, "Content": s.text} for s in segments]
    return json.dumps(rows, ensure_ascii=False)


def window_prefix(index: int) -> str:
    return f"w{index:03d}_"


def window_segments(window: dict) -> list[Segment]:
    """Parsed segments of one window (absolute times, ``w{index}_`` labels).

    A window with a ``keep`` range ``[lo, hi)`` (overlapping windows, see ``window_plan_overlap``)
    keeps only the segments whose midpoint lies in that range; other windows keep everything.
    """
    segments = parse_moss(window["raw"], offset=window["offset"], speaker_prefix=window_prefix(window["index"]))
    if window.get("keep") is None:
        return segments
    lo, hi = window["keep"]
    return [s for s in segments if lo <= (s.start + s.end) / 2 < hi]


def merge_windows(windows: list[dict], speaker_map: dict[str, str] | None = None) -> list[Segment]:
    """Merge per-window outputs. ``windows`` items need ``index``, ``offset`` and ``raw``.

    Without ``speaker_map`` every window keeps its own speakers (M1). With it,
    each ``w{index}_{Sxx}`` label is replaced by ``speaker_map[label]`` (M2); a
    label missing from the map is an error. Windows with a ``keep`` range are stitched
    by segment midpoint (``window_segments``).
    """
    segments = []
    for window in sorted(windows, key=lambda w: w["offset"]):
        for seg in window_segments(window):
            if speaker_map is not None:
                seg = Segment(seg.start, seg.end, speaker_map[seg.speaker], seg.text)
            segments.append(seg)
    return segments


def window_plan_overlap(
    duration: float, window_s: float, overlap_s: float, min_tail_s: float = 0.0
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Overlapping windows of ``window_s`` with stride ``window_s - overlap_s`` and their keep ranges.

    The last window ends at ``duration``; if it adds less than ``min_tail_s`` of new audio beyond the
    previous window it is merged into that one. Each window keeps the segments whose midpoint lies
    between the midpoints of its overlaps with the neighbours (first window from 0, last to
    ``duration``), so every instant is owned by exactly one window. ``overlap_s = 0`` gives the
    ``window_plan`` windows.
    """
    if not 0 <= overlap_s < window_s:
        raise ValueError(f"overlap {overlap_s} must be in [0, {window_s})")
    stride = window_s - overlap_s
    plan, offset = [], 0.0
    while True:
        plan.append((round(offset, 6), round(min(window_s, duration - offset), 6)))
        if offset + window_s >= duration - 1e-6:
            break
        offset += stride
    if len(plan) > 1 and duration - (plan[-2][0] + plan[-2][1]) < min_tail_s:
        plan.pop()
        plan[-1] = (plan[-1][0], round(duration - plan[-1][0], 6))
    keep = []
    for k, (offset, length) in enumerate(plan):
        lo = 0.0 if k == 0 else (offset + plan[k - 1][0] + plan[k - 1][1]) / 2
        hi = duration if k == len(plan) - 1 else (offset + length + plan[k + 1][0]) / 2
        keep.append((round(lo, 6), round(hi, 6)))
    return plan, keep


def fill_gaps(segments: list[Segment], max_gap_s: float) -> list[Segment]:
    """Merge consecutive segments of the same speaker separated by less than ``max_gap_s`` seconds.

    Segments of one speaker are taken in start order; a segment starting less than ``max_gap_s``
    after the current one ends (or overlapping it) is merged into it (text joined with a space).
    ``max_gap_s <= 0`` returns the segments unchanged. Output is in start order.
    """
    if max_gap_s <= 0:
        return segments
    by_speaker: dict[str, list[Segment]] = {}
    for seg in sorted(segments, key=lambda s: (s.start, s.end)):
        run = by_speaker.setdefault(seg.speaker, [])
        if run and seg.start - run[-1].end < max_gap_s:
            last = run[-1]
            run[-1] = Segment(last.start, max(last.end, seg.end), last.speaker, f"{last.text} {seg.text}")
        else:
            run.append(seg)
    return sorted((s for run in by_speaker.values() for s in run), key=lambda s: (s.start, s.end))


def has_loop(text: str) -> bool:
    """True if the upstream VibeVoice repetition detector fires anywhere in ``text``.

    The detector (10+ char pattern x10, or 2-5 word phrase x10, in the last 400
    characters) is applied to every prefix at a 20-character step, i.e. as it
    would have fired during streaming.
    """
    det = RepetitionDetector()
    for end in list(range(LOOP_SCAN_STEP, len(text), LOOP_SCAN_STEP)) + [len(text)]:
        det.text = text[:end]
        if det.check()[0]:
            return True
    return False


def window_plan(duration: float, window_s: float, min_tail_s: float = 0.0) -> list[tuple[float, float]]:
    """Non-overlapping ``(offset, length)`` windows covering ``[0, duration)``.

    A last window shorter than ``min_tail_s`` is merged into the previous one (which then
    lasts up to ``window_s + min_tail_s``); a recording shorter than that is one window.
    """
    plan, offset = [], 0.0
    while offset < duration - 1e-6:
        length = min(window_s, duration - offset)
        plan.append((round(offset, 6), round(length, 6)))
        offset += window_s
    if len(plan) > 1 and plan[-1][1] < min_tail_s:
        tail = plan.pop()
        plan[-1] = (plan[-1][0], round(tail[0] + tail[1] - plan[-1][0], 6))
    return plan
