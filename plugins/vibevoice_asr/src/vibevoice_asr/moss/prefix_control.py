"""P3-E0d prefix controls for M3b (inference only): same prefix layout, no speaker exemplars.

Every window gets a prefix with exactly the layout that run ``mwin-moss-m3b-vllm-20261210-r1``
used for that window (same number of clips, same clip lengths in samples, same positions,
2 s gaps, 2 s tail silence; windows that had no prefix get none):

* ``m3b-silence`` (C): the whole prefix is digital silence (zeros);
* ``m3b-foreign`` (D): every clip slot holds speech of a speaker from *another* session of the
  same dataset, cut from that session's reference annotation (single-speaker, non-overlapping
  speech; own pauses < 0.5 s are bridged, see ``clean_pieces``). Each M3b global id of the
  session is replaced by one fixed donor speaker, so the donor speakers are distinct within a window and consistent across windows, like the
  exemplars they replace. Donor choice (``build_session_plan``): sessions sorted by id; the
  donor sessions of session ``i`` are ``i+1, i+2, ...`` (cyclic), skipping sessions of the
  same speaker group (``group_key``); the speakers of each donor session are shuffled with a
  fixed seed and concatenated into a pool, taken in order; a pool speaker is skipped when its
  longest clean piece is shorter than the longest clip it would have to fill. The clip of
  (window, slot) is a uniformly chosen clean piece that is long enough, at a uniform offset
  (``random.Random(f"{seed}|{session}|{window}|{slot}")``).

Output mapping is the M3b rule without exemplars: segments whose midpoint lies in the prefix
are dropped, kept segments starting inside it are clipped to it, times become absolute
(``memory.map_window`` with ``exemplars=[]``). Rows look like M3b rows (``exemplars`` empty,
no fallback), so ``memory.replay_windows`` / ``local_segments`` / ``session_merge`` (M2 path)
work unchanged; the prefix actually used is stored per window under ``control``.
"""

from __future__ import annotations

import random
import re

import numpy as np

from .memory import MemoryConfig, SessionMemory, subtract

CONTROL_MODES = ("m3b-silence", "m3b-foreign")
TAIL_SILENCE_S = MemoryConfig.m3b().prefix_gap_s  # 2 s
BRIDGE_S = 0.5  # own-speaker pauses shorter than this are kept inside a donor piece


def window_layout(window: dict, sr: int) -> dict:
    """Prefix layout (in samples) of one saved M3b window: total length and clip slots."""
    ex = window["exemplars"]
    if not ex:
        if window["prefix_len"] != 0:
            raise ValueError(f"window {window['index']}: prefix without exemplars")
        return {"index": window["index"], "prefix_samples": 0, "slots": []}
    slots = []
    for k, e in enumerate(ex):
        a, b = int(round(e["pos_start"] * sr)), int(round(e["pos_end"] * sr))
        slots.append({"slot": k, "m3b_speaker": e["speaker"], "start_sample": a, "n_samples": b - a})
    total = slots[-1]["start_sample"] + slots[-1]["n_samples"] + int(round(TAIL_SILENCE_S * sr))
    if abs(total - window["prefix_len"] * sr) > 0.0006 * sr:  # prefix_len is stored rounded to 1 ms
        raise ValueError(f"window {window['index']}: layout {total / sr} s != prefix_len {window['prefix_len']}")
    return {"index": window["index"], "prefix_samples": total, "slots": slots}


def read_rttm(path) -> dict[str, dict[str, list[tuple[float, float]]]]:
    out: dict[str, dict[str, list]] = {}
    for line in open(path):
        f = line.split()
        if not f or f[0] != "SPEAKER":
            continue
        a, d = float(f[3]), float(f[4])
        out.setdefault(f[1], {}).setdefault(f[7], []).append((a, a + d))
    return out


def clean_pieces(
    spk_ivs: dict[str, list[tuple[float, float]]], bridge_s: float = BRIDGE_S
) -> dict[str, list[tuple[float, float]]]:
    """Every reference speaker's speech minus all other speakers' speech (sorted).

    A speaker's own segments less than ``bridge_s`` apart are joined first (short pauses inside a
    turn; DavidAI references are split at every pause), and the join is undone wherever another
    speaker talks, because other speakers' speech is subtracted afterwards.
    """
    out = {}
    for spk, ivs in spk_ivs.items():
        others = [iv for s, v in spk_ivs.items() if s != spk for iv in v]
        merged = []
        for a, b in sorted(ivs):
            if merged and a <= merged[-1][1] + bridge_s:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        out[spk] = sorted(subtract(merged, others))
    return out


def group_key(dataset: str, session: str) -> str:
    """Sessions with the same key may share speakers and are never donors to each other.

    AMI: same meeting series (ES2004a-d); AliMeeting: same room; AISHELL-4: same room size and
    room (``L_R003``); DavidAI: none known (each session is its own group).
    """
    if dataset.startswith("ami"):
        return session[:-1]
    if dataset.startswith("alimeeting"):
        return session.split("_")[0]
    if dataset.startswith("aishell4"):
        m = re.match(r"([LMS]_R\d+)", session)
        return m.group(1) if m else session
    return session


def build_session_plan(
    session: str,
    windows: list[dict],
    *,
    dataset: str,
    sessions: list[str],
    pieces: dict[str, dict[str, list[tuple[float, float]]]],
    audio: dict[str, str],
    sr: int,
    seed: int,
) -> dict:
    """Prefix plan of one session (both controls; ``m3b-silence`` ignores the donor fields)."""
    layouts = [window_layout(w, sr) for w in sorted(windows, key=lambda w: w["index"])]
    need: dict[str, int] = {}  # M3b global id -> longest slot it fills (samples), in order of first use
    for lay in layouts:
        for s in lay["slots"]:
            need[s["m3b_speaker"]] = max(need.get(s["m3b_speaker"], 0), s["n_samples"])
    order = sorted(sessions)
    i = order.index(session)
    gk = group_key(dataset, session)
    pool = []
    for j in range(1, len(order)):
        donor = order[(i + j) % len(order)]
        if group_key(dataset, donor) == gk:
            continue
        spks = sorted(pieces[donor])
        random.Random(f"{seed}|pool|{donor}").shuffle(spks)
        pool += [(donor, s) for s in spks]
    assign, skipped, cursor = {}, [], 0
    for g, n in need.items():
        while True:
            if cursor >= len(pool):
                raise ValueError(f"{session}: donor pool exhausted at {g}")
            donor, spk = pool[cursor]
            cursor += 1
            longest = max((b - a for a, b in pieces[donor][spk]), default=0.0)
            if int(longest * sr) >= n:
                assign[g] = (donor, spk)
                break
            skipped.append([donor, spk])
    out_windows = []
    for lay in layouts:
        slots = []
        for s in lay["slots"]:
            donor, spk = assign[s["m3b_speaker"]]
            n = s["n_samples"]
            rng = random.Random(f"{seed}|{session}|{lay['index']}|{s['slot']}")
            ok = [(a, b) for a, b in pieces[donor][spk] if int(b * sr) - int(np.ceil(a * sr)) >= n]
            a, b = ok[rng.randrange(len(ok))]
            lo, hi = int(np.ceil(a * sr)), int(b * sr) - n
            start = lo + rng.randrange(hi - lo + 1)
            slots.append(
                {
                    **s,
                    "src_session": donor,
                    "src_speaker": spk,
                    "src_audio": audio[donor],
                    "src_start_sample": start,
                    "src_start": round(start / sr, 4),
                    "src_end": round((start + n) / sr, 4),
                }
            )
        out_windows.append({**lay, "slots": slots})
    return {
        "session": session,
        "group": gk,
        "assign": {g: list(v) for g, v in assign.items()},
        "skipped_donor_speakers": skipped,
        "windows": out_windows,
    }


class ControlSession(SessionMemory):
    """M3b-shaped session whose prefix comes from a plan instead of the speaker memory."""

    def __init__(self, wav, sr, plan, control: dict, mode: str, load_donor=None):
        if mode not in CONTROL_MODES:
            raise ValueError(mode)
        cfg = MemoryConfig(gap_s=2.0, prefix_gap_s=TAIL_SILENCE_S, short_fallback=False, campplus_fallback=False)
        super().__init__(wav, sr, plan, use_memory=False, config=cfg)
        if [w["index"] for w in control["windows"]] != list(range(len(plan))):
            raise ValueError(f"plan has {len(control['windows'])} windows, session has {len(plan)}")
        self.control, self.mode, self.load_donor = control, mode, load_donor

    def next_input(self) -> np.ndarray:
        offset, length = self.plan[self.index]
        window = self.wav[int(round(offset * self.sr)) : int(round((offset + length) * self.sr))].astype(np.float32)
        lay = self.control["windows"][self.index]
        prefix = np.zeros(lay["prefix_samples"], dtype=np.float32)
        if self.mode == "m3b-foreign":
            for s in lay["slots"]:
                src = self.load_donor(s["src_audio"])
                clip = src[s["src_start_sample"] : s["src_start_sample"] + s["n_samples"]]
                if len(clip) != s["n_samples"]:
                    raise ValueError(f"donor clip too short: {s}")
                prefix[s["start_sample"] : s["start_sample"] + s["n_samples"]] = clip
        self._pending = {
            "offset": offset,
            "length": len(window) / self.sr,
            "exemplars": [],
            "prefix_len": lay["prefix_samples"] / self.sr,
            "select_stats": {},
        }
        return np.concatenate([prefix, window]) if len(prefix) else window

    def consume(self, raw: str, **extra) -> dict:
        lay = self.control["windows"][self.index]
        rec = super().consume(raw, **extra)
        rec["prefix_len"] = lay["prefix_samples"] / self.sr  # unrounded: replay must drop exactly as online
        rec["control"] = {"mode": self.mode, **lay}
        return rec
