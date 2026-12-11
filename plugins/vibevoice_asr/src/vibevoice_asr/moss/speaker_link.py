"""M2: link per-window MOSS speakers across windows with CAM++ embeddings.

For every (window, local speaker) the speaker's segments inside that window are
cut from the 16 kHz audio (portions overlapping another local speaker's segment
are removed when at least ``MIN_CLEAN_S`` seconds remain), concatenated and
embedded with CAM++ (3D-Speaker ``campplus_cn_en_common``, 80-dim Kaldi fbank
with per-utterance mean normalisation, as in 3D-Speaker ``FBank(mean_nor=True)``).

Clustering is average-linkage agglomerative clustering on cosine similarity
with a cannot-link constraint (two speakers of the same window are never
merged, since the model already separated them), stopping when the best
cluster similarity falls below the threshold. The default threshold 0.4 is the
3D-Speaker ``AHCluster`` default (``fix_cos_thr``), fixed before seeing results.

usage:
  python -m vibevoice_asr.moss.speaker_link RAW_GLOB OUT_DIR --campplus CKPT
      [--path-map /root/data/x=/local/x ...] [--thresholds 0.4,0.3,0.5,0.6] [--device cuda]
Writes OUT_DIR/embeddings.npz, OUT_DIR/speaker_map.thr{t}.json per threshold.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .convert import read_raw
from .format import parse_moss, window_prefix

SR = 16000
MIN_CLEAN_S = 1.0


def speaker_intervals(windows):
    """{label: (window_index, [(start, end), ...])} with overlap-free intervals when long enough."""
    return speaker_intervals_from_segments(
        (
            w["index"],
            w["offset"],
            w["offset"] + w["length"],
            parse_moss(w["raw"], offset=w["offset"], speaker_prefix=window_prefix(w["index"])),
        )
        for w in windows
    )


def speaker_intervals_from_segments(windows):
    """Same as ``speaker_intervals`` for already parsed windows ``(index, lo, hi, segments)``
    (absolute times, labels unique per window)."""
    out = {}
    for index, lo, hi, parsed in windows:
        segs = [(max(lo, s.start), min(hi, s.end), s.speaker) for s in parsed]
        segs = [s for s in segs if s[1] > s[0]]
        labels = {s.speaker for s in parsed}
        for label in labels:
            own = [(a, b) for a, b, k in segs if k == label]
            others = [(a, b) for a, b, k in segs if k != label]
            clean = subtract(own, others)
            use = clean if sum(b - a for a, b in clean) >= MIN_CLEAN_S else own
            out[label] = (index, use)
    return out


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
        result.extend(p for p in pieces if p[1] - p[0] > 0.01)
    return result


def constrained_ahc(sim: np.ndarray, groups: list[int], threshold: float) -> list[int]:
    """Average-linkage AHC; clusters containing the same group (window) never merge."""
    return constrained_ahc_sets(sim, [{g} for g in groups], threshold)[0]


def constrained_ahc_sets(sim: np.ndarray, groups: list[set], threshold: float) -> tuple[list[int], list[dict]]:
    """Average-linkage AHC where item ``i`` belongs to every group in ``groups[i]``; two clusters
    sharing any group never merge (cannot-link). Stops when the best allowed average similarity
    is below ``threshold``. Returns (labels numbered by smallest member, merge log
    ``[{"a": members, "b": members, "sim": average}, ...]`` in merge order)."""
    n = len(groups)
    if n == 0:
        return [], []
    uniq = {g: k for k, g in enumerate(sorted({g for gs in groups for g in gs}))}
    member = np.zeros((n, max(len(uniq), 1)), bool)
    for i, gs in enumerate(groups):
        for g in gs:
            member[i, uniq[g]] = True
    total = sim.astype(np.float64).copy()  # sum of pairwise similarities between clusters
    size = np.ones(n)
    alive = np.ones(n, bool)
    clusters = {i: [i] for i in range(n)}
    log = []
    while alive.sum() > 1:
        avg = total / np.outer(size, size)
        conflict = (member.astype(int) @ member.T.astype(int)) > 0
        blocked = conflict | ~np.outer(alive, alive)
        avg[blocked] = -np.inf
        i, j = np.unravel_index(np.argmax(avg), avg.shape)
        if not np.isfinite(avg[i, j]) or avg[i, j] < threshold:
            break
        i, j = min(i, j), max(i, j)
        log.append({"a": sorted(clusters[i]), "b": sorted(clusters[j]), "sim": float(avg[i, j])})
        total[i, :] += total[j, :]
        total[:, i] += total[:, j]
        size[i] += size[j]
        member[i] |= member[j]
        alive[j] = False
        member[j] = False
        clusters[i] += clusters.pop(j)
    labels = [0] * n
    for c, members in enumerate(sorted(clusters.values(), key=min)):
        for m in members:
            labels[m] = c
    return labels, log


class CamPP:
    def __init__(self, ckpt, device):
        import torch

        from ..campplus.DTDNN import CAMPPlus

        self.torch = torch
        self.device = device
        self.model = CAMPPlus(feat_dim=80, embedding_size=192)
        self.model.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
        self.model.to(device).eval()

    def embed(self, wav: np.ndarray) -> np.ndarray:
        import torchaudio.compliance.kaldi as kaldi

        torch = self.torch
        x = torch.from_numpy(wav.astype(np.float32)).unsqueeze(0)
        feat = kaldi.fbank(x, num_mel_bins=80, sample_frequency=SR, dither=0)
        feat = feat - feat.mean(0, keepdim=True)
        with torch.no_grad():
            emb = self.model(feat.unsqueeze(0).to(self.device))[0].cpu().numpy()
        return emb / (np.linalg.norm(emb) + 1e-9)


def load_audio(path):
    import soundfile as sf

    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != SR:
        import librosa

        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    return wav


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw_glob")
    p.add_argument("out_dir", type=Path)
    p.add_argument("--campplus", required=True)
    p.add_argument("--path-map", action="append", default=[])
    p.add_argument("--thresholds", default="0.4,0.3,0.5,0.6")
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    remap = [m.split("=", 1) for m in args.path_map]
    model = CamPP(args.campplus, args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    store, meta = {}, {}
    for row in read_raw(args.raw_glob):
        path = row["audio_path"]
        for a, b in remap:
            path = path.replace(a, b)
        wav = load_audio(path)
        intervals = speaker_intervals(row["windows"])
        labels = sorted(intervals)
        embs, groups, seconds = [], [], []
        for label in labels:
            win, ivs = intervals[label]
            pieces = [wav[int(a * SR) : int(b * SR)] for a, b in ivs]
            chunk = np.concatenate(pieces) if pieces else np.zeros(0, np.float32)
            seconds.append(len(chunk) / SR)
            groups.append(win)
            embs.append(model.embed(chunk) if len(chunk) >= int(0.1 * SR) else np.full(192, np.nan, np.float32))
        store[row["id"]] = np.stack(embs) if embs else np.zeros((0, 192), np.float32)
        meta[row["id"]] = {"labels": labels, "groups": groups, "seconds": seconds}
        print(row["id"], len(labels), "local speakers", flush=True)
    np.savez(args.out_dir / "embeddings.npz", **store)
    (args.out_dir / "embeddings.meta.json").write_text(json.dumps(meta, indent=1))
    for thr in [float(t) for t in args.thresholds.split(",")]:
        maps = {}
        for sid, m in meta.items():
            e = store[sid]
            if not len(e):
                maps[sid] = {}
                continue
            valid = ~np.isnan(e).any(axis=1)
            sim = np.where(np.outer(valid, valid), np.nan_to_num(e) @ np.nan_to_num(e).T, -1.0)
            lab = constrained_ahc(sim, m["groups"], thr)
            maps[sid] = {label: f"spk{c:02d}" for label, c in zip(m["labels"], lab, strict=False)}
        (args.out_dir / f"speaker_map.thr{thr:g}.json").write_text(json.dumps(maps, indent=1))
        print("threshold", thr, "mean global speakers", np.mean([len(set(v.values())) for v in maps.values()]))


if __name__ == "__main__":
    main()
