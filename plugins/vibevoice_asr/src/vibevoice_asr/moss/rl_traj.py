"""P3 v3 trajectories: K adjacent 90 s windows of one recording, decoded in order with the M3b memory.

A trajectory starts at window ``s`` of a session. The M3b state at that point
(speaker history, next global id, CAM++ speaker bank) comes from a decode of
the frozen initial model over the session (``rl_prep``); from the trajectory's
second window on, the memory also contains the trajectory's own outputs, as in
M3b test-time decoding.

The state is stored compactly: for every global speaker only its best clean
history piece (the one ``memory.select_exemplars`` would pick: longest
overlap-free piece, earliest on ties) and its last activity end are kept, as
two synthetic segments. Later windows lie after every history segment, so
``select_exemplars`` over (synthetic history + own outputs) returns exactly
what it would return over (full history + own outputs); ``test_moss_rl_traj``
checks this against full replays.
"""

from __future__ import annotations

import numpy as np

from .format import Segment
from .memory import MemoryConfig, SessionMemory, global_index, subtract
from .transcript_parser import parse_transcript

MARK_S = 1e-3  # length of the synthetic last-activity marker


def compact_history(history: list[Segment]) -> list[list]:
    """``[[start, end, speaker], ...]`` reproducing ``select_exemplars`` for later windows."""
    out = []
    for spk in sorted({s.speaker for s in history}, key=global_index):
        own = [(s.start, s.end) for s in history if s.speaker == spk and s.end > s.start]
        others = [(s.start, s.end) for s in history if s.speaker != spk and s.end > s.start]
        pieces = subtract(own, others)
        if pieces:
            a, b = max(pieces, key=lambda p: (p[1] - p[0], -p[0]))
            out.append([a, b, spk])
        last = max(s.end for s in history if s.speaker == spk)
        out.append([round(last - MARK_S, 6), last, spk])
    return out


def snapshot(memory: SessionMemory) -> dict:
    """Compact, JSON-able M3b state of ``memory`` before its next window."""
    bank = memory.bank
    return {
        "history": compact_history(memory.history),
        "next_global": memory.next_global,
        "bank": {g: {"sum": [float(x) for x in bank.sum[g]], "weight": float(bank.weight[g])} for g in bank.sum}
        if bank is not None
        else {},
    }


class FileWav:
    """16 kHz mono audio of one session, read lazily from disk (``wav[a:b]`` in samples).

    ``span`` (seconds) is read once and served from memory; other slices (exemplar
    clips from the history) are read on demand.
    """

    def __init__(self, path: str, sr: int, span: tuple[float, float] | None = None, loader=None):
        self.path, self.sr = path, sr
        self._loader = loader
        self._lo = self._hi = 0
        self._buf = np.zeros(0, np.float32)
        if span is not None:
            self._lo = int(round(span[0] * sr))
            self._buf = self._read(self._lo, int(round(span[1] * sr)))
            self._hi = self._lo + len(self._buf)

    def _read(self, a: int, b: int) -> np.ndarray:
        if self._loader is not None:
            return np.asarray(self._loader(self.path, a, b), dtype=np.float32)
        import soundfile as sf

        with sf.SoundFile(self.path) as f:
            if f.samplerate != self.sr:
                raise ValueError(f"{self.path}: {f.samplerate} Hz, expected {self.sr}")
            f.seek(max(0, a))
            x = f.read(max(0, b - max(0, a)), dtype="float32", always_2d=True)
        return x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]

    def __getitem__(self, key):
        if not isinstance(key, slice) or key.step not in (None, 1):
            raise TypeError("FileWav supports contiguous slices only")
        a, b = key.start or 0, key.stop
        if self._lo <= a and b <= self._hi:
            return self._buf[a - self._lo : b - self._lo]
        return self._read(a, b)


def restore(state: dict, wav, sr: int, plan: list[tuple[float, float]], embed) -> SessionMemory:
    """M3b ``SessionMemory`` over ``plan`` (the trajectory's windows) starting from ``state``."""
    mem = SessionMemory(wav, sr, plan, use_memory=True, config=MemoryConfig.m3b(), embed=embed)
    mem.history = [Segment(float(a), float(b), spk, "") for a, b, spk in state["history"]]
    mem.next_global = int(state["next_global"])
    for g, v in state["bank"].items():
        mem.bank.sum[g] = np.asarray(v["sum"], dtype=np.float64)
        mem.bank.weight[g] = float(v["weight"])
    return mem


def window_validity(raw: str, *, truncated: bool, input_s: float) -> tuple[bool, str]:
    """Invalid = generation hit the token cap, unparseable non-empty text, or impossible times."""
    if truncated:
        return False, "truncated"
    segs = parse_transcript(raw)
    if raw.strip() and not segs:
        return False, "unparsed"
    for s in segs:
        if not (0 <= s.start <= s.end <= input_s + 2.0):
            return False, "bad_time"
    return True, ""


def local_window_segments(mem, n_before: int, rec: dict) -> list[Segment]:
    """The window's kept output with the model's local labels (absolute times)."""
    inv = {g: k for k, g in rec["local_to_global"].items()}
    if len(inv) != len(rec["local_to_global"]):
        raise ValueError(f"local->global mapping is not one-to-one: {rec['local_to_global']}")
    return [Segment(s.start, s.end, inv[s.speaker], s.text) for s in mem.segments[n_before:]]
