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


def merge_windows(windows: list[dict], speaker_map: dict[str, str] | None = None) -> list[Segment]:
    """Merge per-window outputs. ``windows`` items need ``index``, ``offset`` and ``raw``.

    Without ``speaker_map`` every window keeps its own speakers (M1). With it,
    each ``w{index}_{Sxx}`` label is replaced by ``speaker_map[label]`` (M2); a
    label missing from the map is an error.
    """
    segments = []
    for window in sorted(windows, key=lambda w: w["offset"]):
        for seg in parse_moss(window["raw"], offset=window["offset"], speaker_prefix=window_prefix(window["index"])):
            if speaker_map is not None:
                seg = Segment(seg.start, seg.end, speaker_map[seg.speaker], seg.text)
            segments.append(seg)
    return segments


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


def window_plan(
    duration: float, window_s: float, min_tail_s: float = 0.0, offset_s: float = 0.0
) -> list[tuple[float, float]]:
    """Non-overlapping windows; merge a tail shorter than ``min_tail_s`` into its predecessor."""
    if window_s <= 0 or duration < 0 or not 0 <= min_tail_s <= window_s or not 0 <= offset_s < window_s:
        raise ValueError("Invalid window duration or minimum tail")
    if offset_s:
        prefix = min(offset_s, duration)
        plan = [(0.0, prefix)] if prefix else []
        plan.extend(
            (round(start + prefix, 6), length) for start, length in window_plan(duration - prefix, window_s, min_tail_s)
        )
        return plan
    plan, offset = [], 0.0
    while offset < duration - 1e-6:
        length = min(window_s, duration - offset)
        plan.append((round(offset, 6), round(length, 6)))
        offset += window_s
    if len(plan) > 1 and plan[-1][1] < min_tail_s:
        tail = plan.pop()
        plan[-1] = (plan[-1][0], round(tail[0] + tail[1] - plan[-1][0], 6))
    return plan
