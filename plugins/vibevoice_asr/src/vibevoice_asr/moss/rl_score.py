"""P3 v3 rewards: per-window score (R_win) and score after CAM++ linking (R_linked).

Both use ``score = 1 - 0.5*min(cpWER, 1) - 0.5*min(DER, 1)``.

* DER: 10 ms frames, collar 0.25 s around every reference segment boundary and
  reference-overlap regions excluded (the md-eval ``-c 0.25`` / ``nooverlap``
  protocol of ``_protocol``), optimal one-to-one speaker mapping (Hungarian on
  scored overlap time). ``tests/test_moss_rl_score.py`` checks it against
  MeetEval md-eval when MeetEval is installed.
* cpWER: per-speaker token streams (time order), optimal one-to-one assignment
  of reference to hypothesis speakers on Levenshtein distance; unmatched
  speakers count all their tokens. Tokens: every CJK character is one token,
  every lowercase latin/digit/apostrophe run is one token (Chinese by
  character, English by word), punctuation dropped.
* R_win: each window separately, hypothesis = that window's kept output with the
  model's local labels (prefix segments already dropped, absolute times).
* R_linked: the K windows' local outputs are linked by the M2 recipe
  (``speaker_link``: overlap-free speech when >= 1 s else all of it, CAM++, 0.1 s
  embedding floor, cannot-link inside a window, average-linkage AHC, threshold
  0.4) and scored against the reference over the whole trajectory span.

Reference items: ``segments`` ``[start, end, speaker]`` (DER) and ``words``
``[start, end, speaker, text]`` (cpWER; a TextGrid interval is one item). A
reference text item belongs to the window that contains its midpoint.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from .format import Segment
from .rl_data import MAX_REF_CONTEXT_S

FRAME_S = 0.01
COLLAR_S = 0.25
DER_WEIGHT = 0.5
TOKEN_RE = re.compile(r"[㐀-䶿一-鿿豈-﫿]|[a-z0-9']+")


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t.strip("'")]


@dataclass(frozen=True)
class RewardConfig:
    """Explicit scoring protocol; source overrides affect DER references only."""

    der_collar: float = COLLAR_S
    der_include_overlap: bool = False
    ref_merge_gap_s: float = 0.0
    ref_merge_gap_s_by_source: dict[str, float] = field(default_factory=lambda: {"ami_train": 1.0})
    w_der: float = DER_WEIGHT
    w_cpwer: float = 1.0 - DER_WEIGHT
    protocol: str = "v2"

    def __post_init__(self):
        object.__setattr__(self, "ref_merge_gap_s_by_source", dict(self.ref_merge_gap_s_by_source))
        if not isinstance(self.der_include_overlap, bool):
            raise ValueError("der_include_overlap must be boolean")
        values = [self.der_collar, self.ref_merge_gap_s, self.w_der, self.w_cpwer]
        values.extend(self.ref_merge_gap_s_by_source.values())
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("Reward parameters must be finite and nonnegative")
        if self.protocol not in ("v2", "legacy"):
            raise ValueError("protocol must be v2 or legacy")
        if max([self.der_collar, self.ref_merge_gap_s, *self.ref_merge_gap_s_by_source.values()]) > MAX_REF_CONTEXT_S:
            raise ValueError(f"Reference merge gap or DER collar exceeds exported context limit {MAX_REF_CONTEXT_S} s")

    def effective(self, source: str) -> dict:
        result = asdict(self)
        result["ref_merge_gap_s"] = self.ref_merge_gap_s_by_source.get(source, self.ref_merge_gap_s)
        return result


def reference_items(segments, *, source: str, config: RewardConfig, offset=0.0, audio_length=None):
    """Derive DER turns and untouched lexical items from the sole fine-grained reference."""
    words = [(float(item["start"]), float(item["end"]), item["speaker"], item["text"]) for item in segments]
    if config.protocol == "legacy":
        if audio_length is None:
            raise ValueError("legacy reference reconstruction requires audio_length and absolute offset")
        words = [(start + offset, end + offset, speaker, text) for start, end, speaker, text in words]
    gap = config.effective(source)["ref_merge_gap_s"]
    turns = []
    for speaker in sorted({item[2] for item in words}):
        current = None
        for start, end, _, _ in sorted((item for item in words if item[2] == speaker), key=lambda item: item[:2]):
            distance = start - current[1] if current is not None else math.inf
            merge = distance < gap if config.protocol == "legacy" else distance <= gap
            if current is not None and merge and (config.protocol != "legacy" or gap > 0):
                current[1] = max(current[1], end)
            else:
                if current is not None:
                    turns.append(tuple(current))
                current = [start, end, speaker]
        if current is not None:
            turns.append(tuple(current))
    if config.protocol == "legacy":
        quantized = []
        for start, end, speaker in turns:
            quantized_start = float(f"{start:.3f}")
            quantized_end = quantized_start + float(f"{end - start:.3f}")
            if quantized_end > offset - 1 and quantized_start < offset + audio_length + 1:
                quantized.append(
                    (
                        round(max(quantized_start, offset - 1), 3),
                        round(min(quantized_end, offset + audio_length + 1), 3),
                        speaker,
                    )
                )
        turns = quantized
        words = [item for item in words if offset <= (item[0] + item[1]) / 2 < offset + audio_length]
    return sorted(turns), words


def language_tokens(text: str, language: str | None = None) -> list[str]:
    """English cpWER and Chinese cpCER, selected by explicit language metadata."""
    if language is None or language.lower() in ("en", "english", "en-us"):
        return tokens(text)
    if language.lower() in ("zh", "chinese", "zh-cn", "mandarin", "ja", "japanese", "ko", "korean", "th", "thai"):
        return [character for character in text.lower() if unicodedata.category(character)[0] in "LNM"]
    raise ValueError(f"Unsupported scoring language: {language!r}")


# ---------------------------------------------------------------- DER


def _frames(lo: float, hi: float) -> int:
    return max(0, int(round((hi - lo) / FRAME_S)))


def _activity(items, labels, lo, n):
    act = np.zeros((len(labels), n), bool)
    index = {k: i for i, k in enumerate(labels)}
    for a, b, spk in items:
        i0 = max(0, int(round((a - lo) / FRAME_S)))
        i1 = min(n, int(round((b - lo) / FRAME_S)))
        if i1 > i0:
            act[index[spk], i0:i1] = True
    return act


def der_counts(reference, hypothesis, lo: float, hi: float, *, collar: float = COLLAR_S, skip_overlap: bool = True):
    """DER counts (seconds) inside ``[lo, hi)``.

    ``reference``/``hypothesis``: iterables of ``(start, end, speaker)``. Returns
    ``{"ref", "miss", "fa", "conf", "der", "n_ref_spk", "n_hyp_spk"}``; ``der`` is
    ``None`` when no reference speech is scored.
    """
    from scipy.optimize import linear_sum_assignment

    n = _frames(lo, hi)
    ref = [(a, b, s) for a, b, s in reference if b > a]
    hyp = [(a, b, s) for a, b, s in hypothesis if b > a]
    rl = sorted({s for a, b, s in ref if min(b, hi) > max(a, lo)})
    hl = sorted({s for a, b, s in hyp if min(b, hi) > max(a, lo)})
    R = _activity([x for x in ref if x[2] in rl], rl, lo, n)
    H = _activity([x for x in hyp if x[2] in hl], hl, lo, n)
    scored = np.ones(n, bool)
    if collar > 0:
        for a, b, _ in ref:
            for t in (a, b):
                i0 = max(0, int(round((t - collar - lo) / FRAME_S)))
                i1 = min(n, int(round((t + collar - lo) / FRAME_S)))
                if i1 > i0:
                    scored[i0:i1] = False
    rc = R.sum(0) if len(rl) else np.zeros(n, int)
    hc = H.sum(0) if len(hl) else np.zeros(n, int)
    if skip_overlap:
        scored &= rc <= 1
    rc_s, hc_s = rc[scored], hc[scored]
    miss = np.maximum(rc_s - hc_s, 0).sum()
    fa = np.maximum(hc_s - rc_s, 0).sum()
    matched = 0
    if len(rl) and len(hl):
        # md-eval chooses the speaker map on all of [lo, hi) (collars and overlaps included),
        # then counts correctly attributed time in the scored region only.
        full = (R.astype(np.int32) @ H.T.astype(np.int32)).astype(float)
        r, c = linear_sum_assignment(-full)
        ov = R[:, scored].astype(np.int32) @ H[:, scored].T.astype(np.int32)
        matched = ov[r, c].sum()
    conf = np.minimum(rc_s, hc_s).sum() - matched
    ref_t = rc_s.sum()
    out = {
        "ref": ref_t * FRAME_S,
        "miss": miss * FRAME_S,
        "fa": fa * FRAME_S,
        "conf": conf * FRAME_S,
        "n_ref_spk": len(rl),
        "n_hyp_spk": len(hl),
    }
    out["der"] = (miss + fa + conf) / ref_t if ref_t > 0 else None
    return out


# ---------------------------------------------------------------- cpWER


def levenshtein(a: list[str], b: list[str]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    try:
        from rapidfuzz.distance import Levenshtein

        return int(Levenshtein.distance(a, b))
    except ImportError:
        pass
    vocab = {}
    ai = np.array([vocab.setdefault(t, len(vocab)) for t in a])
    bi = np.array([vocab.setdefault(t, len(vocab)) for t in b])
    steps = np.arange(len(bi) + 1)
    prev = steps.copy()
    for i in range(1, len(ai) + 1):
        # substitution/match and deletion; insertion cur[j] = min(best[j], cur[j-1] + 1) is a
        # running minimum of (best - j) shifted back by j.
        best = np.minimum(prev[:-1] + (bi != ai[i - 1]), prev[1:] + 1)
        prev = np.minimum.accumulate(np.concatenate([[i], best]) - steps) + steps
    return int(prev[-1])


def cpwer_counts(ref_streams: dict[str, list[str]], hyp_streams: dict[str, list[str]]):
    """``{"errors", "length", "cpwer"}``; ``cpwer`` is None when the reference is empty."""
    from scipy.optimize import linear_sum_assignment

    rk = [k for k, v in ref_streams.items() if v]
    hk = [k for k, v in hyp_streams.items() if v]
    n_ref = sum(len(ref_streams[k]) for k in rk)
    if not rk or not hk:
        errors = n_ref + sum(len(hyp_streams[k]) for k in hk)
    else:
        size = max(len(rk), len(hk))
        cost = np.zeros((size, size))
        for i in range(size):
            for j in range(size):
                r = ref_streams[rk[i]] if i < len(rk) else []
                h = hyp_streams[hk[j]] if j < len(hk) else []
                cost[i, j] = levenshtein(r, h)
        r, c = linear_sum_assignment(cost)
        errors = int(cost[r, c].sum())
    return {"errors": errors, "length": n_ref, "cpwer": errors / n_ref if n_ref else None}


def streams(items, *, by_midpoint_in=None, language=None):
    """Token streams per speaker from ``(start, end, speaker, text)`` items in time order."""
    out = {}
    for a, b, spk, text in sorted(items, key=lambda x: (x[0], x[1])):
        if by_midpoint_in is not None:
            lo, hi = by_midpoint_in
            if not lo <= (a + b) / 2 < hi:
                continue
        out.setdefault(spk, []).extend(language_tokens(text, language))
    return out


# ---------------------------------------------------------------- scores


def combine(der: float | None, cpwer: float | None, *, der_weight: float = DER_WEIGHT) -> float:
    """``1 - w*min(DER,1) - (1-w)*min(cpWER,1)``; an empty reference with spurious output counts 1."""
    return 1.0 - der_weight * min(der, 1.0) - (1 - der_weight) * min(cpwer, 1.0)


def _empty_ref_rate(hyp_amount: float) -> float:
    return 0.0 if hyp_amount <= 0 else 1.0


def score_span(
    ref_segments, ref_words, hyp: list[Segment], lo: float, hi: float, *, config=None, language=None
) -> dict:
    """Score ``hyp`` (any labels) against the reference inside ``[lo, hi)``."""
    config = config or RewardConfig()
    if config.protocol == "legacy":
        language = None
    d = der_counts(
        ref_segments,
        [(s.start, s.end, s.speaker) for s in hyp],
        lo,
        hi,
        collar=config.der_collar,
        skip_overlap=not config.der_include_overlap,
    )
    hyp_items = [(s.start, s.end, s.speaker, s.text) for s in hyp]
    w = cpwer_counts(
        streams(ref_words, by_midpoint_in=(lo, hi), language=language),
        streams(hyp_items, by_midpoint_in=(lo, hi), language=language),
    )
    der = d["der"] if d["der"] is not None else _empty_ref_rate(d["fa"])
    cpwer = w["cpwer"] if w["cpwer"] is not None else _empty_ref_rate(w["errors"])
    return {
        "score": 1.0 - config.w_der * min(der, 1.0) - config.w_cpwer * min(cpwer, 1.0),
        "der": der,
        "cpwer": cpwer,
        "ref_s": d["ref"],
        "miss_s": d["miss"],
        "fa_s": d["fa"],
        "conf_s": d["conf"],
        "cp_err": w["errors"],
        "cp_len": w["length"],
        "spk_err": d["n_hyp_spk"] - d["n_ref_spk"],
    }


@dataclass
class WindowOutput:
    """One rollout window after M3b output mapping (``memory.local_segments``)."""

    index: int  # position in the trajectory
    lo: float  # absolute window start
    hi: float  # absolute window end
    segments: list[Segment]  # local labels, absolute times, prefix segments dropped
    valid: bool = True


def score_trajectory(row: dict, windows: list[WindowOutput], *, config: RewardConfig) -> dict:
    """Score v2 trajectory-local outputs using only the row's fine-grained segments."""
    reference, words = reference_items(
        row["segments"],
        source=row["source"],
        config=config,
        offset=row["offset"],
        audio_length=row["audio_length"],
    )
    if config.protocol == "legacy":
        offset = row["offset"]
        windows = [
            replace(
                window,
                lo=window.lo + offset,
                hi=window.hi + offset,
                segments=[
                    Segment(item.start + offset, item.end + offset, item.speaker, item.text) for item in window.segments
                ],
            )
            for window in windows
        ]
    return trajectory_reward(windows, reference, words, mode="win", config=config, language=row["language"])


def link_windows(windows: list[WindowOutput], wav_slice, embed, *, threshold: float = 0.4) -> dict[str, str]:
    """M2 linking of the windows' local speakers. Returns ``{"w{i}_{Sxx}": "spkNN"}``.

    ``wav_slice(a, b)`` returns 16 kHz audio for absolute seconds; ``embed(wav)`` a unit vector.
    """
    from .session_merge import m2_cluster
    from .speaker_link import SR, speaker_intervals_from_segments

    parsed = [
        (w.index, w.lo, w.hi, [Segment(s.start, s.end, f"w{w.index:03d}_{s.speaker}", s.text) for s in w.segments])
        for w in windows
    ]
    intervals = speaker_intervals_from_segments(parsed)
    labels = sorted(intervals)
    embs, groups = [], []
    for label in labels:
        win, ivs = intervals[label]
        pieces = [wav_slice(a, b) for a, b in ivs]
        chunk = np.concatenate(pieces).astype(np.float32) if pieces else np.zeros(0, np.float32)
        groups.append(win)
        embs.append(embed(chunk) if len(chunk) >= int(0.1 * SR) else np.full(192, np.nan, np.float32))
    return m2_cluster(labels, groups, embs, threshold)


def trajectory_reward(
    windows: list[WindowOutput],
    ref_segments,
    ref_words,
    *,
    mode: str,
    wav_slice=None,
    embed=None,
    linked_weight_win: float = 0.5,
    threshold: float = 0.4,
    config: RewardConfig | None = None,
    language: str | None = None,
) -> dict:
    """Reward and monitoring fields for one trajectory.

    ``mode``: ``"main"`` (R_linked + 0.5*mean R_win) or ``"win"`` (mean R_win). R_linked is always
    computed when ``embed`` is given (logged in both modes). An invalid window makes the whole
    trajectory's reward 0 (both components are still logged from the parsed output).
    """
    if mode not in ("main", "win"):
        raise ValueError(f"unknown reward mode {mode!r}")
    out = {"n_windows": len(windows), "invalid": int(not all(w.valid for w in windows))}
    wins = [
        score_span(ref_segments, ref_words, w.segments, w.lo, w.hi, config=config, language=language) for w in windows
    ]
    out["r_win"] = float(np.mean([s["score"] for s in wins]))
    for key in ("der", "cpwer", "spk_err"):
        out[f"win_{key}"] = float(np.mean([s[key] for s in wins]))
    for key in ("ref_s", "miss_s", "fa_s", "conf_s", "cp_err", "cp_len"):
        out[f"win_{key}"] = float(sum(s[key] for s in wins))
    out["win_abs_spk_err"] = float(np.mean([abs(s["spk_err"]) for s in wins]))
    if embed is not None:
        mapping = link_windows(windows, wav_slice, embed, threshold=threshold)
        linked = [
            Segment(s.start, s.end, mapping[f"w{w.index:03d}_{s.speaker}"], s.text) for w in windows for s in w.segments
        ]
        lo, hi = windows[0].lo, windows[-1].hi
        lk = score_span(ref_segments, ref_words, linked, lo, hi, config=config, language=language)
        out["r_linked"] = lk["score"]
        for key in ("der", "cpwer", "spk_err", "ref_s", "miss_s", "fa_s", "conf_s", "cp_err", "cp_len"):
            out[f"lnk_{key}"] = float(lk[key])
        out["lnk_abs_spk_err"] = float(abs(lk["spk_err"]))
    elif mode == "main":
        raise ValueError("R-main needs the CAM++ embedder")
    raw = out["r_linked"] + linked_weight_win * out["r_win"] if mode == "main" else out["r_win"]
    out["reward_raw"] = raw
    out["score"] = 0.0 if out["invalid"] else float(raw)
    if not math.isfinite(out["score"]):
        raise ValueError(f"non-finite reward {out}")
    return out
