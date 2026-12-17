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
from dataclasses import dataclass

import numpy as np

from .format import Segment

FRAME_S = 0.01
COLLAR_S = 0.25
DER_WEIGHT = 0.5
TOKEN_RE = re.compile(r"[㐀-䶿一-鿿豈-﫿]|[a-z0-9']+")


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t.strip("'")]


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


def streams(items, *, by_midpoint_in=None):
    """Token streams per speaker from ``(start, end, speaker, text)`` items in time order."""
    out = {}
    for a, b, spk, text in sorted(items, key=lambda x: (x[0], x[1])):
        if by_midpoint_in is not None:
            lo, hi = by_midpoint_in
            if not lo <= (a + b) / 2 < hi:
                continue
        out.setdefault(spk, []).extend(tokens(text))
    return out


# ---------------------------------------------------------------- scores


def combine(der: float | None, cpwer: float | None, *, der_weight: float = DER_WEIGHT) -> float:
    """``1 - w*min(DER,1) - (1-w)*min(cpWER,1)``; an empty reference with spurious output counts 1."""
    return 1.0 - der_weight * min(der, 1.0) - (1 - der_weight) * min(cpwer, 1.0)


def _empty_ref_rate(hyp_amount: float) -> float:
    return 0.0 if hyp_amount <= 0 else 1.0


def score_span(ref_segments, ref_words, hyp: list[Segment], lo: float, hi: float) -> dict:
    """Score ``hyp`` (any labels) against the reference inside ``[lo, hi)``."""
    d = der_counts(ref_segments, [(s.start, s.end, s.speaker) for s in hyp], lo, hi)
    hyp_items = [(s.start, s.end, s.speaker, s.text) for s in hyp]
    w = cpwer_counts(streams(ref_words, by_midpoint_in=(lo, hi)), streams(hyp_items, by_midpoint_in=(lo, hi)))
    der = d["der"] if d["der"] is not None else _empty_ref_rate(d["fa"])
    cpwer = w["cpwer"] if w["cpwer"] is not None else _empty_ref_rate(w["errors"])
    return {
        "score": combine(der, cpwer),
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


def window_purity(reference, hypothesis: list[Segment], lo: float, hi: float) -> float:
    """Reference-speaker-time-weighted segment purity, invariant to Hungarian label mapping.

    Use full segment speech, without DER collars or overlap exclusion. Repeated
    reference intervals of one speaker count once; simultaneous different
    speakers each contribute their speaker time. Empty intersections are neutral.
    """
    weighted_purity = 0.0
    reference_speech = 0.0
    for segment in hypothesis:
        left, right = max(lo, segment.start), min(hi, segment.end)
        by_speaker = {}
        for start, end, speaker in reference:
            clipped_start, clipped_end = max(left, start), min(right, end)
            if clipped_end > clipped_start:
                by_speaker.setdefault(speaker, []).append((clipped_start, clipped_end))
        durations = []
        for intervals in by_speaker.values():
            duration = 0.0
            previous_end = left
            for start, end in sorted(intervals):
                duration += max(0.0, end - max(start, previous_end))
                previous_end = max(previous_end, end)
            durations.append(duration)
        weight = sum(durations)
        if weight > 0:
            weighted_purity += max(durations)
            reference_speech += weight
    return weighted_purity / reference_speech if reference_speech > 0 else 1.0


@dataclass
class WindowOutput:
    """One rollout window after M3b output mapping (``memory.local_segments``)."""

    index: int  # position in the trajectory
    lo: float  # absolute window start
    hi: float  # absolute window end
    segments: list[Segment]  # local labels, absolute times, prefix segments dropped
    valid: bool = True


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
    purity_weight: float = 0.0,
) -> dict:
    """Reward and monitoring fields for one trajectory.

    ``mode``: ``"main"`` (R_linked + 0.5*mean R_win) or ``"win"`` (mean R_win). R_linked is always
    computed when ``embed`` is given (logged in both modes). An invalid window makes the whole
    trajectory's reward 0 (both components are still logged from the parsed output).
    """
    if mode not in ("main", "win"):
        raise ValueError(f"unknown reward mode {mode!r}")
    if not math.isfinite(purity_weight) or purity_weight < 0:
        raise ValueError(f"invalid purity weight {purity_weight!r}")
    out = {"n_windows": len(windows), "invalid": int(not all(w.valid for w in windows))}
    wins = [score_span(ref_segments, ref_words, w.segments, w.lo, w.hi) for w in windows]
    out["r_win"] = float(np.mean([s["score"] for s in wins]))
    purities = [window_purity(ref_segments, w.segments, w.lo, w.hi) for w in windows]
    out["win_purity"] = float(np.mean(purities))
    out["purity_penalty"] = purity_weight * (1.0 - out["win_purity"])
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
        lk = score_span(ref_segments, ref_words, linked, lo, hi)
        out["r_linked"] = lk["score"]
        for key in ("der", "cpwer", "spk_err", "ref_s", "miss_s", "fa_s", "conf_s", "cp_err", "cp_len"):
            out[f"lnk_{key}"] = float(lk[key])
        out["lnk_abs_spk_err"] = float(abs(lk["spk_err"]))
    elif mode == "main":
        raise ValueError("R-main needs the CAM++ embedder")
    raw = out["r_linked"] + linked_weight_win * out["r_win"] if mode == "main" else out["r_win"]
    raw -= out["purity_penalty"]
    out["reward_raw"] = raw
    out["score"] = 0.0 if out["invalid"] else float(raw)
    if not math.isfinite(out["score"]):
        raise ValueError(f"non-finite reward {out}")
    return out
