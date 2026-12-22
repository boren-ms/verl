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

M3b (``MemoryConfig.m3b()``) changes three rules and keeps everything else:

* silences: 2 s between clips and 2 s between the prefix and the window;
* no short fallback: a speaker without a clean piece of at least 3 s gets no
  exemplar in this window (counted as ``skipped``) and is reconsidered in
  later windows as its history grows;
* CAM++ fallback for local speakers left unmapped by the prefix (``resolve``):
  their non-overlapping speech inside the window (>= ``FALLBACK_SPEECH_S`` = 1 s)
  is embedded and compared (cosine) with every existing global speaker's mean
  embedding (all its speech assigned so far); the best one with similarity
  >= ``LINK_THRESHOLD`` (0.4, as M2) that is not already used in this window
  takes it, otherwise a new global id is created.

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
FALLBACK_SPEECH_S = 1.0  # M3b: minimum non-overlapping window speech for a CAM++ decision
LINK_THRESHOLD = 0.4  # M3b: cosine threshold, same as M2 (3D-Speaker AHCluster default)


@dataclass(frozen=True)
class MemoryConfig:
    gap_s: float = GAP_S
    prefix_gap_s: float = PREFIX_GAP_S
    short_fallback: bool = True  # M3: use a 1-3 s clip when no 3 s clip exists
    campplus_fallback: bool = False  # M3b: CAM++ matching of unmapped local speakers
    link_threshold: float = LINK_THRESHOLD
    fallback_speech_s: float = FALLBACK_SPEECH_S

    @classmethod
    def m3(cls):
        return cls()

    @classmethod
    def m3b(cls):
        return cls(gap_s=2.0, prefix_gap_s=2.0, short_fallback=False, campplus_fallback=True)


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


def select_exemplars(
    history: list[Segment], *, max_speakers: int = MAX_SPEAKERS, short_fallback: bool = True
) -> tuple[list[Exemplar], dict]:
    """Pick one clean clip per global speaker from ``history`` (absolute times, global labels).

    With ``short_fallback=False`` (M3b) a speaker without a clean piece of at least
    ``MIN_EXEMPLAR_S`` is skipped instead of getting a shorter clip.
    """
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
        if length < (FALLBACK_MIN_S if short_fallback else MIN_EXEMPLAR_S):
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


def build_prefix(
    wav: np.ndarray, sr: int, exemplars: list[Exemplar], *, gap_s: float = GAP_S, prefix_gap_s: float = PREFIX_GAP_S
) -> tuple[np.ndarray, list[Exemplar], float]:
    """Concatenate exemplar clips (``gap_s`` apart) and a ``prefix_gap_s`` gap before the window.

    Returns (prefix audio, exemplars with their prefix positions, prefix length in seconds).
    """
    if not exemplars:
        return np.zeros(0, dtype=np.float32), [], 0.0
    parts, placed, cursor = [], [], 0
    gap = np.zeros(int(round(gap_s * sr)), dtype=np.float32)
    for k, ex in enumerate(exemplars):
        if k:
            parts.append(gap)
            cursor += len(gap)
        clip = wav[int(round(ex.src_start * sr)) : int(round(ex.src_end * sr))].astype(np.float32)
        placed.append(Exemplar(ex.speaker, ex.src_start, ex.src_end, cursor / sr, (cursor + len(clip)) / sr, ex.short))
        parts.append(clip)
        cursor += len(clip)
    parts.append(np.zeros(int(round(prefix_gap_s * sr)), dtype=np.float32))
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
    fallback: list[dict] = field(default_factory=list)  # M3b CAM++ decisions, one per unmapped local speaker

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
    resolve=None,
) -> WindowMapping:
    """Map one window's raw MOSS output (times relative to the prefixed input) to global speakers/times.

    ``resolve(unmapped, segments, occupied)`` (M3b) is called with the local speakers that the
    prefix did not map (order of first appearance in the kept output), the kept segments
    (absolute times, *local* labels) and the global ids already used in this window; it returns
    one record per unmapped local speaker with ``assigned`` = an existing global id or ``None``
    (new id).
    """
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
    kept = []  # absolute times, local labels
    for s in segs:
        if (s.start + s.end) / 2 < prefix_len:
            counts["dropped_prefix_segments"] += 1
            continue
        start = s.start
        if start < prefix_len:
            counts["clipped_straddle"] += 1
            start = prefix_len
        kept.append(
            Segment(
                round(start - prefix_len + window_offset, 3),
                round(s.end - prefix_len + window_offset, 3),
                s.speaker,
                s.text,
            )
        )
    unmapped = []
    for s in kept:
        if s.speaker not in local_to_global and s.speaker not in unmapped:
            unmapped.append(s.speaker)
    fallback = []
    if resolve is not None and unmapped:
        occupied = set(local_to_global.values())
        fallback = resolve(list(unmapped), list(kept), set(occupied))
        if [r["local"] for r in fallback] != unmapped:
            raise ValueError(f"fallback records {[r['local'] for r in fallback]} != unmapped {unmapped}")
        for r in fallback:
            g = r["assigned"]
            if g is None:
                continue
            if g in occupied or global_index(g) >= next_global:
                raise ValueError(f"fallback assigns {r['local']} to unavailable global {g}")
            occupied.add(g)
            local_to_global[r["local"]] = g
    out = []
    for s in kept:
        if s.speaker not in local_to_global:
            local_to_global[s.speaker] = global_label(next_global)
            next_global += 1
        out.append(Segment(s.start, s.end, local_to_global[s.speaker], s.text))
    return WindowMapping(out, local_to_global, exemplar_local, followed, literal, counts, next_global, fallback)


def clean_intervals(segments: list[Segment], speaker: str, lo: float, hi: float) -> list[tuple[float, float]]:
    """``speaker``'s speech inside [lo, hi] minus every other speaker's segments."""
    own = [(max(lo, s.start), min(hi, s.end)) for s in segments if s.speaker == speaker]
    own = [(a, b) for a, b in own if b > a]
    others = [(s.start, s.end) for s in segments if s.speaker != speaker and s.end > s.start]
    return subtract(own, others)


class SpeakerBank:
    """M3b: running mean CAM++ embedding per global speaker and the fallback decision rule.

    ``embed(wav) -> unit vector``. A global speaker's embedding is the duration-weighted mean of
    the embeddings of its non-overlapping speech in every window so far (windows contributing
    at least ``min_speech_s``).
    """

    def __init__(self, embed, wav: np.ndarray, sr: int, *, threshold: float, min_speech_s: float):
        self.embed, self.wav, self.sr = embed, wav, sr
        self.threshold, self.min_speech_s = threshold, min_speech_s
        self.sum: dict[str, np.ndarray] = {}
        self.weight: dict[str, float] = {}

    def _speech(self, ivs):
        pieces = [self.wav[int(round(a * self.sr)) : int(round(b * self.sr))] for a, b in ivs]
        chunk = np.concatenate(pieces).astype(np.float32) if pieces else np.zeros(0, np.float32)
        return chunk, len(chunk) / self.sr

    def mean(self, g: str) -> np.ndarray:
        v = self.sum[g] / self.weight[g]
        return v / (np.linalg.norm(v) + 1e-9)

    def resolve(self, unmapped, segments, occupied, lo, hi) -> list[dict]:
        used = set(occupied)
        records = []
        for local in unmapped:
            chunk, speech = self._speech(clean_intervals(segments, local, lo, hi))
            rec = {"local": local, "speech_s": round(speech, 3), "sims": {}, "best": None, "assigned": None}
            if speech < self.min_speech_s:
                rec["reason"] = "short"
                records.append(rec)
                continue
            e = np.asarray(self.embed(chunk), dtype=np.float64)
            e = e / (np.linalg.norm(e) + 1e-9)
            sims = {g: float(self.mean(g) @ e) for g in sorted(self.sum, key=global_index)}
            rec["sims"] = {g: round(v, 4) for g, v in sims.items()}
            if sims:
                top = max(sims, key=lambda g: (sims[g], -global_index(g)))
                rec["best"], rec["best_occupied"] = top, top in used
            cands = {g: v for g, v in sims.items() if g not in used}
            if not sims:
                rec["reason"] = "no_candidates"
            elif not cands:
                rec["reason"] = "all_occupied"
            else:
                best = max(cands, key=lambda g: (cands[g], -global_index(g)))
                if cands[best] >= self.threshold:
                    rec["assigned"], rec["reason"] = best, "merged"
                    used.add(best)
                else:
                    rec["reason"] = "below_threshold"
            records.append(rec)
        return records

    def update(self, segments: list[Segment], lo: float, hi: float) -> None:
        for g in sorted({s.speaker for s in segments}, key=global_index):
            chunk, speech = self._speech(clean_intervals(segments, g, lo, hi))
            if speech < self.min_speech_s:
                continue
            e = np.asarray(self.embed(chunk), dtype=np.float64)
            e = e / (np.linalg.norm(e) + 1e-9)
            self.sum[g] = self.sum.get(g, 0.0) + speech * e
            self.weight[g] = self.weight.get(g, 0.0) + speech


def clip_to_window(segments: list[Segment], lo: float, hi: float) -> list[Segment]:
    out = []
    for s in segments:
        a, b = max(lo, s.start), min(hi, s.end)
        if b > a:
            out.append(Segment(a, b, s.speaker, s.text))
    return out


class SessionMemory:
    """Sequential M3 state for one session (pure bookkeeping, no model)."""

    def __init__(
        self,
        wav: np.ndarray,
        sr: int,
        plan: list[tuple[float, float]],
        *,
        use_memory: bool = True,
        config: MemoryConfig | None = None,
        embed=None,
    ):
        self.wav, self.sr, self.plan, self.use_memory = wav, sr, plan, use_memory
        self.config = config or MemoryConfig.m3()
        self.bank = None
        if self.config.campplus_fallback:
            if embed is None:
                raise ValueError("M3b CAM++ fallback needs an embed function")
            self.bank = SpeakerBank(
                embed, wav, sr, threshold=self.config.link_threshold, min_speech_s=self.config.fallback_speech_s
            )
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
        cfg = self.config
        exemplars, stats = (
            ([], {})
            if not (self.use_memory and self.history)
            else select_exemplars(self.history, short_fallback=cfg.short_fallback)
        )
        prefix, placed, prefix_len = build_prefix(
            self.wav, self.sr, exemplars, gap_s=cfg.gap_s, prefix_gap_s=cfg.prefix_gap_s
        )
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
        lo, hi = p["offset"], p["offset"] + p["length"]
        resolve = None
        if self.bank is not None and self.next_global > 1:

            def resolve(unmapped, segments, occupied):
                return self.bank.resolve(unmapped, segments, occupied, lo, hi)

        m = map_window(
            raw,
            exemplars=p["exemplars"],
            prefix_len=p["prefix_len"],
            window_offset=p["offset"],
            next_global=self.next_global,
            resolve=resolve,
        )
        self.next_global = m.next_global
        self.segments.extend(m.segments)
        self.history.extend(clip_to_window(m.segments, lo, hi))
        if self.bank is not None:
            self.bank.update(m.segments, lo, hi)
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
            "fallback": m.fallback,
            **extra,
        }
        self.windows.append(rec)
        self.index += 1
        self._pending = None
        return rec


def replay_windows(windows: list[dict]) -> list[WindowMapping]:
    """Recompute every window's mapping of a saved M3/M3b session from its raw outputs and stored exemplars.

    M3b CAM++ fallback decisions are taken from the stored ``fallback`` records (the
    unmapped local speakers must match them). Returned in window order.
    """
    out, next_global = [], 1
    for w in sorted(windows, key=lambda w: w["index"]):
        exemplars = [Exemplar(**e) for e in w["exemplars"]]
        stored = w.get("fallback") or []
        m = map_window(
            w["raw"],
            exemplars=exemplars,
            prefix_len=w["prefix_len"],
            window_offset=w["offset"],
            next_global=next_global,
            resolve=(lambda unmapped, segments, occupied, stored=stored: stored) if stored else None,
        )
        if m.local_to_global != w["local_to_global"]:
            raise ValueError(f"replay mismatch in window {w['index']}: {m.local_to_global} != {w['local_to_global']}")
        next_global = m.next_global
        out.append(m)
    return out


def replay(windows: list[dict]) -> list[Segment]:
    """Global segments of a saved M3/M3b session (``replay_windows`` concatenated)."""
    return [s for m in replay_windows(windows) for s in m.segments]


def local_segments(m: WindowMapping) -> list[Segment]:
    """The window's kept output with the model's *local* labels (prefix segments dropped, absolute times)."""
    inv = {g: k for k, g in m.local_to_global.items()}
    if len(inv) != len(m.local_to_global):
        raise ValueError(f"local->global mapping is not one-to-one: {m.local_to_global}")
    return [Segment(s.start, s.end, inv[s.speaker], s.text) for s in m.segments]
