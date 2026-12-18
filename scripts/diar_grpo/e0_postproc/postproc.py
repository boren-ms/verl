"""diar-grpo E0: pause-splitting post-processing of B0 VibeVoice outputs (no re-decoding).

Reads a merged decode ``details.jsonl`` (B0 run), re-parses every row exactly as
``vibevoice_asr.meeting_eval --lenient-parse`` does, rewrites the time boundaries of the
DER-scored segments, and writes a new ``details.jsonl`` whose ``raw_response`` is the
re-serialized segment list (``truncated`` cleared, since the list is now complete JSON).
The new file is then scored with the unchanged ``meeting_eval``.

Speaker labels are never changed. Text is never changed: when a segment is split, its
original Content is cut into contiguous pieces (whitespace tokens for English, characters
for Chinese) and the pieces concatenate back to the original string, so speaker-wise and
time-ordered word streams (WER / ORC-WER / cpWER) are unchanged. A DER-scored event tag
(``[unintelligible speech]``) is not lexical: every piece of it keeps the complete tag.

Variants
  P0  no post-processing (re-serialization only; must reproduce B0 scores)
  P1  energy VAD inside each segment: split at silences >= 0.3 s, trim to voiced frames
  P2  as P1 with silences >= 0.5 s
  P3  forced alignment (torchaudio MMS_FA, English only): split at word gaps >= 0.3 s,
      segment bounds = first word start .. last word end
  P4  P1, then merge pieces < 0.2 s back into the neighbouring piece of the same segment
  --pad X widens every piece by X s per side (inside the original segment, never into a neighbour)

Segments that the post-processing cannot handle (no voiced frame, alignment infeasible,
missing speaker, non-speech tags) keep their original boundaries; their counts are
written to the stats file.

usage: postproc.py --variant P1 --details IN --audio-dir DIR --lang en --out OUT [--stats S]
"""

import argparse
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import vibevoice_asr.meeting_eval as me

me.LENIENT = True
EXCLUDED = me.DER_SPEECH_EXCLUDED

# energy VAD
HOP = 0.01
WIN = 0.025


class Audio:
    def __init__(self, path):
        self.path = path
        self._x = None

    def load(self):
        if self._x is None:
            x, sr = sf.read(self.path, dtype="float32", always_2d=True)
            self._x, self.sr = x.mean(axis=1), sr
        return self._x, self.sr

    def energy_db(self):
        """Frame log-energy (25 ms window, 10 ms hop) of the whole recording, cached."""
        if getattr(self, "_db", None) is None:
            x, sr = self.load()
            hop, win = int(round(HOP * sr)), int(round(WIN * sr))
            n = max(1, (len(x) - win) // hop + 1)
            idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
            # chunked to bound memory on hour-long recordings
            e = np.empty(n, dtype=np.float64)
            for a in range(0, n, 200000):
                fr = x[idx[a : a + 200000]].astype(np.float64)
                e[a : a + 200000] = np.mean(fr * fr, axis=1)
            self._db = 10 * np.log10(e + 1e-10)
        return self._db


def vad_threshold(db, alpha):
    """Per-recording threshold between the noise floor (p10) and the speech level (p95)."""
    lo, hi = np.percentile(db, 10), np.percentile(db, 95)
    return lo + alpha * (hi - lo)


def runs(mask):
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def vad_pieces(audio, start, end, min_sil, thr, rel_db=None):
    """Voiced pieces of [start, end): bridge silences < min_sil, trim to voiced frames.

    With ``rel_db`` the threshold is per segment: max(recording floor p10 + 3 dB, segment p95 - rel_db),
    so a quiet speaker's segment is judged against its own level rather than the loudest speaker's.
    """
    db = audio.energy_db()
    a = int(math.floor(start / HOP))
    b = min(int(math.ceil(end / HOP)), len(db))
    if b <= a:
        return None
    if rel_db is not None:
        thr = max(audio.floor_db + 3.0, np.percentile(db[a:b], 95) - rel_db)
    voiced = db[a:b] > thr
    r = runs(voiced)
    if not r:
        return None
    pieces = [list(r[0])]
    gap = int(round(min_sil / HOP))
    for s, e in r[1:]:
        if s - pieces[-1][1] < gap:
            pieces[-1][1] = e
        else:
            pieces.append([s, e])
    out = []
    for s, e in pieces:
        ps = max(start, (a + s) * HOP)
        pe = min(end, (a + e) * HOP + (WIN - HOP))  # last voiced window ends WIN after its start
        if pe > ps:
            out.append((ps, pe))
    return out or None


def merge_short(pieces, min_len):
    """Merge pieces shorter than min_len into the nearer neighbour (the gap is absorbed)."""
    pieces = [list(p) for p in pieces]
    while len(pieces) > 1:
        lens = [e - s for s, e in pieces]
        i = int(np.argmin(lens))
        if lens[i] >= min_len:
            break
        if i == 0:
            j = 1
        elif i == len(pieces) - 1:
            j = i - 1
        else:
            j = i - 1 if pieces[i][0] - pieces[i - 1][1] <= pieces[i + 1][0] - pieces[i][1] else i + 1
        lo, hi = min(i, j), max(i, j)
        pieces[lo] = [pieces[lo][0], pieces[hi][1]]
        del pieces[hi]
    return [tuple(p) for p in pieces]


def text_units(text, lang):
    """Contiguous units whose concatenation is exactly ``text``."""
    if lang == "zh":
        return list(text)
    units = re.findall(r"\s*\S+", text)
    tail = text[len("".join(units)) :]
    if units:
        units[-1] += tail
    elif tail:
        units = [tail]
    return units


def split_text_by_duration(text, lang, pieces):
    units = text_units(text, lang)
    total = sum(e - s for s, e in pieces)
    out, k, cum = [], 0, 0.0
    for i, (s, e) in enumerate(pieces):
        cum += e - s
        j = len(units) if i == len(pieces) - 1 else int(round(len(units) * cum / total))
        out.append("".join(units[k:j]).strip())
        k = max(k, j)
    return out


# ---------------------------------------------------------------- forced alignment (P3)
class Aligner:
    SR = 16000

    def __init__(self, threads, device="cpu", cache=None):
        import torch
        import torchaudio

        torch.set_num_threads(threads)
        self.device = device
        # word-time cache shared across seeds: (audio, start, end, text) -> times
        self.cache_path, self.cache = cache, {}
        if cache and Path(cache).exists():
            for line in Path(cache).read_text().splitlines():
                k, v = json.loads(line)
                self.cache[tuple(k)] = v
        self.torch, self.F = torch, torchaudio.functional
        self.resample = torchaudio.functional.resample
        b = torchaudio.pipelines.MMS_FA
        self.model = b.get_model(with_star=True).eval().to(device)
        self.dict = b.get_dict(star="*")

    def word_tokens(self, word):
        w = "".join(c for c in word.lower().replace("’", "'") if c in self.dict and c not in "-*")
        return w

    def align(self, audio, start, end, units):
        """Word (start, end) times for each unit, or None if alignment is infeasible (cached)."""
        key = (os.path.basename(audio.path), start, end, "".join(units))
        if key not in self.cache:
            t = self._align(audio, start, end, units)
            self.cache[key] = t
            if self.cache_path:
                with open(self.cache_path, "a") as fh:
                    fh.write(json.dumps([list(key), t]) + "\n")
        t = self.cache[key]
        return None if t is None else [tuple(x) for x in t]

    def _align(self, audio, start, end, units):
        torch = self.torch
        x, sr = audio.load()
        seg = torch.from_numpy(x[int(start * sr) : int(math.ceil(end * sr))].copy())
        if sr != self.SR:
            seg = self.resample(seg, sr, self.SR)
        if seg.numel() < self.SR * 0.1 or seg.numel() > self.SR * 600:
            return None
        words = [self.word_tokens(u) for u in units]
        toks, owner = [], []
        for i, w in enumerate(words):
            if w:
                toks.extend(self.dict[c] for c in w)
                owner.extend([i] * len(w))
            else:  # numbers, symbols: absorb as an unknown word
                toks.append(self.dict["*"])
                owner.append(i)
        with torch.inference_mode():
            try:
                em, _ = self.model(seg[None].to(self.device))
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                em, _ = self.model.to("cpu")(seg[None])
                self.model.to(self.device)
        em = torch.log_softmax(em.float().cpu(), dim=-1)
        T = em.shape[1]
        repeats = sum(1 for a, b in zip(toks, toks[1:]) if a == b)
        if T < len(toks) + repeats:
            return None
        ali, scores = self.F.forced_align(em, torch.tensor([toks], dtype=torch.int32), blank=0)
        ali = ali[0].tolist()
        spans = self.F.merge_tokens(torch.tensor(ali), scores[0].exp())
        if len(spans) != len(toks):
            return None
        fdur = seg.numel() / self.SR / T
        times = [[math.inf, -math.inf] for _ in units]
        for sp, i in zip(spans, owner):
            times[i][0] = min(times[i][0], start + sp.start * fdur)
            times[i][1] = max(times[i][1], start + sp.end * fdur)
        return [list(t) for t in times]


def pad_pieces(pieces, pad, start, end):
    """Widen each piece by ``pad`` on both sides, inside [start, end] and without overlapping neighbours."""
    out = []
    for i, (s, e) in enumerate(pieces):
        lo = start if i == 0 else (pieces[i - 1][1] + s) / 2
        hi = end if i == len(pieces) - 1 else (e + pieces[i + 1][0]) / 2
        out.append((max(lo, s - pad), min(hi, e + pad)))
    return out


def fa_pieces(times, units, min_gap, start, end):
    groups = [[0]]
    for i in range(1, len(units)):
        if times[i][0] - times[groups[-1][-1]][1] >= min_gap:
            groups.append([i])
        else:
            groups[-1].append(i)
    pieces, texts = [], []
    for g in groups:
        s = max(start, times[g[0]][0])
        e = min(end, max(times[i][1] for i in g))
        pieces.append((s, e))
        texts.append("".join(units[i] for i in g).strip())
    return pieces, texts


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["P0", "P1", "P2", "P3", "P4"])
    ap.add_argument("--details", type=Path, required=True)
    ap.add_argument("--audio-dir", type=Path)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stats", type=Path)
    ap.add_argument("--alpha", type=float, default=0.3, help="VAD threshold position between p10 and p95 dB")
    ap.add_argument("--min-sil", type=float, default=None)
    ap.add_argument("--merge-short", type=float, default=0.2)
    ap.add_argument("--rel-db", type=float, default=None, help="per-segment threshold: segment p95 minus this (dB)")
    ap.add_argument("--pad", type=float, default=0.0, help="widen pieces by this many seconds per side")
    ap.add_argument("--device", default=os.environ.get("E0_DEVICE", "cpu"))
    ap.add_argument("--align-cache", default=None)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("E0_THREADS", 8)))
    args = ap.parse_args()
    min_sil = args.min_sil if args.min_sil is not None else {"P2": 0.5}.get(args.variant, 0.3)
    aligner = Aligner(args.threads, args.device, args.align_cache) if args.variant == "P3" else None

    rows = [json.loads(l) for l in args.details.read_text().splitlines() if l.strip()]
    stats = dict(
        variant=args.variant,
        min_sil=min_sil,
        alpha=args.alpha,
        rel_db=args.rel_db,
        pad=args.pad,
        sessions=len(rows),
        seg_in=0,
        seg_out=0,
        kept_no_voice=0,
        kept_align_fail=0,
        split_segments=0,
    )
    with args.out.open("w") as fo:
        for row in rows:
            parsed, failure = me.parse_row(row)
            audio = None
            if args.variant != "P0":
                audio = Audio(str(args.audio_dir / os.path.basename(row["audio_path"] or f"{row['id']}.wav")))
                thr = vad_threshold(audio.energy_db(), args.alpha) if args.variant in ("P1", "P2", "P4") else None
                audio.floor_db = np.percentile(audio.energy_db(), 10) if thr is not None else None
            new = []
            for seg in parsed:
                item = {"Start": seg["start_s"], "End": seg["end_s"]}
                if seg["speaker"] is not None:
                    item["Speaker"] = seg["speaker"]
                item["Content"] = seg["text"]
                scored = (
                    seg["text"].strip().lower() not in EXCLUDED
                    and seg["speaker"] is not None
                    and math.isfinite(seg["start_s"])
                    and 0 <= seg["start_s"] < seg["end_s"]
                )
                if not scored:
                    new.append(item)
                    continue
                stats["seg_in"] += 1
                if args.variant == "P0":
                    new.append(item)
                    stats["seg_out"] += 1
                    continue
                s, e = seg["start_s"], seg["end_s"]
                if args.variant == "P3":
                    units = text_units(seg["text"], args.lang)
                    times = aligner.align(audio, s, e, units) if units else None
                    if times is None:
                        stats["kept_align_fail"] += 1
                        new.append(item)
                        stats["seg_out"] += 1
                        continue
                    pieces, texts = fa_pieces(times, units, min_sil, s, e)
                else:
                    pieces = vad_pieces(audio, s, e, min_sil, thr, args.rel_db)
                    if pieces is None:
                        stats["kept_no_voice"] += 1
                        new.append(item)
                        stats["seg_out"] += 1
                        continue
                    if args.variant == "P4":
                        pieces = merge_short(pieces, args.merge_short)
                    texts = split_text_by_duration(seg["text"], args.lang, pieces)
                if args.pad:
                    pieces = pad_pieces(pieces, args.pad, s, e)
                if not me.is_spoken(seg):
                    # A DER-scored event tag such as "[unintelligible speech]" is not lexical: every piece keeps
                    # the complete tag, so the pieces stay excluded from WER/cpWER exactly like the original.
                    texts = [seg["text"]] * len(pieces)
                else:
                    assert re.sub(r"\s", "", "".join(texts)) == re.sub(r"\s", "", seg["text"]), (row["id"], seg)
                if len(pieces) > 1:
                    stats["split_segments"] += 1
                for (ps, pe), t in zip(pieces, texts):
                    piece = {"Start": round(ps, 3), "End": round(pe, 3), "Speaker": seg["speaker"], "Content": t}
                    if piece["End"] <= piece["Start"]:
                        piece["End"] = piece["Start"] + 0.001
                    new.append(piece)
                    stats["seg_out"] += 1
            out = dict(row)
            out["raw_response"] = json.dumps(new, ensure_ascii=False)
            out["truncated"] = False
            out["postproc"] = {"variant": args.variant, "source_parse_failure": failure}
            fo.write(json.dumps(out, ensure_ascii=False) + "\n")
            print(row["id"], len(parsed), len(new), flush=True)
    if args.stats:
        args.stats.write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
