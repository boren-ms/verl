"""M3: windowed MOSS decoding with an audio speaker memory (inference only).

Windows are the same non-overlapping 90 s windows as M1/M2 (``format.window_plan``)
and are decoded in order. From the second window on, every global speaker seen
so far (S01..SN, numbered by first appearance) contributes one exemplar clip
taken from the model's *own* earlier output:

* candidates are that speaker's segments (clipped to their window) with every
  other speaker's segments subtracted, so the clip overlaps nobody else;
* the longest clean piece is chosen; pieces of at least ``MIN_EXEMPLAR_S``
  (3 s) are preferred, longer pieces are centre-cropped to ``MAX_EXEMPLAR_S``
  (6 s); if a speaker has no 3 s piece the longest piece of at least
  ``FALLBACK_MIN_S`` is used (counted as ``short``), otherwise the speaker gets
  no exemplar (counted as ``skipped``);
* at most ``MAX_SPEAKERS`` (8) exemplars; when more speakers exist the most
  recently active ones are kept (then re-sorted by global index).

The model input is ``clip_1 + 0.5 s + clip_2 + ... + clip_k + 1.0 s + window``.
Output mapping:

* the model's output is parsed with the official parser (``format.parse_moss``);
* exemplar ``i`` gets the local speaker with the largest overlap with its span
  in the prefix ("majority duration"); spans covered by several local speakers
  (``multi``) or by none (``empty``) are counted; when one local speaker wins
  several exemplars (``collision``) it keeps the one with the largest overlap;
* segments whose midpoint lies in the prefix (``t < prefix_len``) are dropped and
  never scored; kept segments starting inside the prefix are clipped to it;
* local speakers mapped from exemplar ``i`` become that exemplar's global id;
  other local speakers get new global ids in order of first appearance;
* times become ``t - prefix_len + window_offset``.

Prefix-order adherence: exemplar ``i`` (1-based position in the prefix) is
"followed" when its majority local speaker is the ``i``-th distinct local
speaker in order of first appearance in the whole output.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .format import Segment, parse_moss

MIN_EXEMPLAR_S = 3.0
MAX_EXEMPLAR_S = 6.0
FALLBACK_MIN_S = 1.0
MAX_SPEAKERS = 8
GAP_S = 0.5
PREFIX_GAP_S = 1.0


def global_label(index: int) -> str:
    return f"S{index:02d}"


def global_index(label: str) -> int:
    return int(label[1:])


@dataclass(frozen=True)
class Exemplar:
    speaker: str  # global label
    src_start: float  # absolute session time of the clip
    src_end: float
    pos_start: float = 0.0  # position inside the model input (prefix)
    pos_end: float = 0.0
    short: bool = False


def subtract(intervals, holes):
    result = []
    for a, b in intervals:
        pieces = [(a, b)]
        for ha, hb in holes:
            nxt = []
            for pa, pb in pieces:
                if hb <= pa or ha >= pb:
                    nxt.append((pa, pb))
                    continue
                if ha > pa:
                    nxt.append((pa, ha))
                if hb < pb:
                    nxt.append((hb, pb))
            pieces = nxt
        result.extend(p for p in pieces if p[1] - p[0] > 1e-6)
    return result


def select_exemplars(history: list[Segment], *, max_speakers: int = MAX_SPEAKERS) -> tuple[list[Exemplar], dict]:
    """Pick one clean clip per global speaker from ``history`` (absolute times, global labels)."""
    stats = {"short": 0, "skipped": 0, "dropped_over_max": 0}
    speakers = sorted({s.speaker for s in history}, key=global_index)
    last_active = {spk: max(s.end for s in history if s.speaker == spk) for spk in speakers}
    chosen = []
    for spk in speakers:
        own = [(s.start, s.end) for s in history if s.speaker == spk and s.end > s.start]
        others = [(s.start, s.end) for s in history if s.speaker != spk and s.end > s.start]
        pieces = subtract(own, others)
        if not pieces:
            stats["skipped"] += 1
            continue
        a, b = max(pieces, key=lambda p: (p[1] - p[0], -p[0]))
        length = b - a
        if length < FALLBACK_MIN_S:
            stats["skipped"] += 1
            continue
        short = length < MIN_EXEMPLAR_S
        if length > MAX_EXEMPLAR_S:
            mid = (a + b) / 2
            a, b = mid - MAX_EXEMPLAR_S / 2, mid + MAX_EXEMPLAR_S / 2
        stats["short"] += short
        chosen.append(Exemplar(spk, round(a, 3), round(b, 3), short=short))
    if len(chosen) > max_speakers:
        keep = sorted(chosen, key=lambda e: (-last_active[e.speaker], global_index(e.speaker)))[:max_speakers]
        stats["dropped_over_max"] = len(chosen) - max_speakers
        chosen = sorted(keep, key=lambda e: global_index(e.speaker))
    return chosen, stats


def build_prefix(wav: np.ndarray, sr: int, exemplars: list[Exemplar]) -> tuple[np.ndarray, list[Exemplar], float]:
    """Concatenate exemplar clips (0.5 s apart) and a 1 s gap.

    Returns (prefix audio, exemplars with their prefix positions, prefix length in seconds).
    """
    if not exemplars:
        return np.zeros(0, dtype=np.float32), [], 0.0
    parts, placed, cursor = [], [], 0
    gap = np.zeros(int(round(GAP_S * sr)), dtype=np.float32)
    for k, ex in enumerate(exemplars):
        if k:
            parts.append(gap)
            cursor += len(gap)
        clip = wav[int(round(ex.src_start * sr)) : int(round(ex.src_end * sr))].astype(np.float32)
        placed.append(Exemplar(ex.speaker, ex.src_start, ex.src_end, cursor / sr, (cursor + len(clip)) / sr, ex.short))
        parts.append(clip)
        cursor += len(clip)
    parts.append(np.zeros(int(round(PREFIX_GAP_S * sr)), dtype=np.float32))
    cursor += len(parts[-1])
    return np.concatenate(parts), placed, cursor / sr


def _overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


@dataclass
class WindowMapping:
    segments: list[Segment]  # absolute time, global labels
    local_to_global: dict[str, str]
    exemplar_local: list[str | None]  # majority local label per exemplar
    followed: list[bool]  # prefix-order adherence per exemplar
    literal_followed: list[bool]  # majority local label == S{i:02d}
    counts: dict = field(default_factory=dict)
    next_global: int = 1

    def to_json(self):
        d = asdict(self)
        d["segments"] = [[s.start, s.end, s.speaker, s.text] for s in self.segments]
        return d


def map_window(
    raw: str,
    *,
    exemplars: list[Exemplar],
    prefix_len: float,
    window_offset: float,
    next_global: int,
) -> WindowMapping:
    """Map one window's raw MOSS output (times relative to the prefixed input) to global speakers/times."""
    segs = parse_moss(raw)
    counts = {"multi": 0, "empty": 0, "collision": 0, "dropped_prefix_segments": 0, "clipped_straddle": 0}
    order = []
    for s in segs:
        if s.speaker not in order:
            order.append(s.speaker)
    exemplar_local, best_overlap = [], []
    for ex in exemplars:
        cover = {}
        for s in segs:
            ov = _overlap(s.start, s.end, ex.pos_start, ex.pos_end)
            if ov > 0:
                cover[s.speaker] = cover.get(s.speaker, 0.0) + ov
        if not cover:
            counts["empty"] += 1
            exemplar_local.append(None)
            best_overlap.append(0.0)
            continue
        if len(cover) > 1:
            counts["multi"] += 1
        label = max(cover, key=lambda k: (cover[k], -order.index(k)))
        exemplar_local.append(label)
        best_overlap.append(cover[label])
    local_to_global = {}
    for k, (ex, label) in enumerate(zip(exemplars, exemplar_local, strict=False)):
        if label is None:
            continue
        rivals = [j for j, other in enumerate(exemplar_local) if other == label]
        if len(rivals) > 1:
            winner = max(rivals, key=lambda j: (best_overlap[j], -j))
            if k == rivals[0]:
                counts["collision"] += len(rivals) - 1
            if k != winner:
                continue
        local_to_global[label] = ex.speaker
    followed = [
        label is not None and label in order and order.index(label) == k for k, label in enumerate(exemplar_local)
    ]
    literal = [label == global_label(k + 1) for k, label in enumerate(exemplar_local)]
    out = []
    for s in segs:
        if (s.start + s.end) / 2 < prefix_len:
            counts["dropped_prefix_segments"] += 1
            continue
        start = s.start
        if start < prefix_len:
            counts["clipped_straddle"] += 1
            start = prefix_len
        if s.speaker not in local_to_global:
            local_to_global[s.speaker] = global_label(next_global)
            next_global += 1
        out.append(
            Segment(
                round(start - prefix_len + window_offset, 3),
                round(s.end - prefix_len + window_offset, 3),
                local_to_global[s.speaker],
                s.text,
            )
        )
    return WindowMapping(out, local_to_global, exemplar_local, followed, literal, counts, next_global)


def clip_to_window(segments: list[Segment], lo: float, hi: float) -> list[Segment]:
    out = []
    for s in segments:
        a, b = max(lo, s.start), min(hi, s.end)
        if b > a:
            out.append(Segment(a, b, s.speaker, s.text))
    return out


class SessionMemory:
    """Sequential M3 state for one session (pure bookkeeping, no model)."""

    def __init__(self, wav: np.ndarray, sr: int, plan: list[tuple[float, float]], *, use_memory: bool = True):
        self.wav, self.sr, self.plan, self.use_memory = wav, sr, plan, use_memory
        self.index = 0
        self.history: list[Segment] = []  # clipped to windows, for exemplar choice
        self.segments: list[Segment] = []  # all mapped output (scored)
        self.next_global = 1
        self.windows: list[dict] = []
        self._pending = None

    def done(self) -> bool:
        return self.index >= len(self.plan)

    def next_input(self) -> np.ndarray:
        offset, length = self.plan[self.index]
        window = self.wav[int(round(offset * self.sr)) : int(round((offset + length) * self.sr))].astype(np.float32)
        exemplars, stats = ([], {}) if not (self.use_memory and self.history) else select_exemplars(self.history)
        prefix, placed, prefix_len = build_prefix(self.wav, self.sr, exemplars)
        self._pending = {
            "offset": offset,
            "length": len(window) / self.sr,
            "exemplars": placed,
            "prefix_len": prefix_len,
            "select_stats": stats,
        }
        return np.concatenate([prefix, window]) if len(prefix) else window

    def consume(self, raw: str, **extra) -> dict:
        p = self._pending
        m = map_window(
            raw,
            exemplars=p["exemplars"],
            prefix_len=p["prefix_len"],
            window_offset=p["offset"],
            next_global=self.next_global,
        )
        self.next_global = m.next_global
        self.segments.extend(m.segments)
        self.history.extend(clip_to_window(m.segments, p["offset"], p["offset"] + p["length"]))
        rec = {
            "index": self.index,
            "offset": p["offset"],
            "length": round(p["length"], 3),
            "prefix_len": round(p["prefix_len"], 3),
            "exemplars": [asdict(e) for e in p["exemplars"]],
            "select_stats": p["select_stats"],
            "raw": raw,
            "local_to_global": m.local_to_global,
            "exemplar_local": m.exemplar_local,
            "followed": m.followed,
            "literal_followed": m.literal_followed,
            "map_counts": m.counts,
            **extra,
        }
        self.windows.append(rec)
        self.index += 1
        self._pending = None
        return rec


def replay(windows: list[dict]) -> list[Segment]:
    """Recompute the global segments of a saved M3 session from its raw outputs and stored exemplars."""
    out, next_global = [], 1
    for w in sorted(windows, key=lambda w: w["index"]):
        exemplars = [Exemplar(**e) for e in w["exemplars"]]
        m = map_window(
            w["raw"],
            exemplars=exemplars,
            prefix_len=w["prefix_len"],
            window_offset=w["offset"],
            next_global=next_global,
        )
        if m.local_to_global != w["local_to_global"]:
            raise ValueError(f"replay mismatch in window {w['index']}: {m.local_to_global} != {w['local_to_global']}")
        next_global = m.next_global
        out.extend(m.segments)
    return out
