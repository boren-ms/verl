"""P3 v3 data preparation (CPU, except the CAM++ state replay).

Subcommands:

``ami-moe``  full-recording AMI (IHM mix) sessions from the moe_en ``full_v1`` source chunks
    (``.info`` word annotations with recording-level speakers + ``.audio`` FLAC records).
    Writes ``audio/<id>.wav`` (16 kHz mono), ``manifest.jsonl``, ``reference.seglst.json``
    (one entry per word), ``reference.rttm`` (same-speaker words merged across pauses
    < ``--merge-gap``), ``reference.uem`` and ``receipt.json``.

``isolation``  ID / AMI-meeting / audio-hash overlap audit of training manifests against the
    evaluation sets (DavidAI, AMI dev, AMI-IHM/SDM, AISHELL-4, AliMeeting test/eval).

``trajectories``  trajectory rows from a frozen-model M3b decode of the training sessions: K
    adjacent 90 s windows (K drawn from ``--k``), tiling each session in order; the M3b state
    before the first window (``rl_traj.snapshot``, CAM++ bank replayed on ``--device``) and the
    reference items inside the trajectory span. Every state is checked: the compact history must
    select exactly the exemplars the M3b decode used at that window.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import struct
from pathlib import Path

import numpy as np

SR = 16000
TAG_RE = re.compile(r"<[^<>]*>|\[[^\[\]]*\]")


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ AMI from moe chunks


def read_info(raw: bytes) -> dict[int, dict]:
    if raw[:8] != b"Info\x01\x00\x00\x00":
        raise ValueError("Unexpected Info chunk header")
    records, offset = {}, 8
    while offset < len(raw):
        index, size = struct.unpack_from("<II", raw, offset)
        offset += 8
        records[index] = json.loads(raw[offset : offset + size])
        offset += size
    return records


def iter_audio(path: Path):
    with open(path, "rb") as f:
        if f.read(9) != b"Audio\x01\x00\x00\x00":
            raise ValueError(f"Unexpected Audio chunk header: {path}")
        while head := f.read(8):
            index, size = struct.unpack("<II", head)
            yield index, f.read(size)


def merge_turns(words, gap):
    """Same-speaker words joined across pauses shorter than ``gap`` (seconds)."""
    out = []
    for spk in sorted({w[2] for w in words}):
        cur = None
        for a, b, _, _ in sorted((w for w in words if w[2] == spk), key=lambda w: (w[0], w[1])):
            if cur and a - cur[1] < gap:
                cur[1] = max(cur[1], b)
            else:
                if cur:
                    out.append(tuple(cur))
                cur = [a, b, spk]
        if cur:
            out.append(tuple(cur))
    return sorted(out)


def ami_moe(args):
    import soundfile as sf
    from scipy.signal import resample_poly

    out = Path(args.output_dir)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    rows, seglst, rttm, uem, audit = [], [], [], [], {}
    for info_path in sorted(Path(args.chunks_dir).glob("*.info")):
        records = read_info(info_path.read_bytes())
        for index, blob in iter_audio(info_path.with_suffix(".audio")):
            rec = records[index]
            m = re.search(r"([A-Z]{2}\d{4}[a-z]?)", rec["filename"])
            if not m:
                raise ValueError(f"no AMI meeting id in {rec['filename']}")
            sid = m[1]
            wav, rate = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
            wav = wav.mean(axis=1)
            if rate != SR:
                g = np.gcd(rate, SR)
                wav = resample_poly(wav, SR // g, rate // g).astype(np.float32)
            dst = out / "audio" / f"{sid}.wav"
            sf.write(dst, wav, SR, subtype="PCM_16")
            duration = len(wav) / SR
            words = []
            for a, b, text, spk in rec["segmentation_with_spkid"]:
                a, b, text = float(a), float(b), " ".join(str(text).split())
                if text and 0 <= a < b <= duration + 0.5:
                    words.append((round(a, 3), round(min(b, duration), 3), str(spk), text))
            words.sort()
            for a, b, spk, text in words:
                seglst.append({"session_id": sid, "speaker": spk, "start_time": a, "end_time": b, "words": text})
            for a, b, spk in merge_turns(words, args.merge_gap):
                rttm.append(f"SPEAKER {sid} 1 {a:.3f} {b - a:.3f} <NA> <NA> {spk} <NA> <NA>\n")
            uem.append(f"{sid} 1 0.000 {duration:.3f}\n")
            rows.append(
                {
                    "id": sid,
                    "recording_id": sid,
                    "audio_path": f"{args.remote_audio_root.rstrip('/')}/{dst.name}",
                    "duration": round(duration, 4),
                    "condition": args.condition,
                    "language": "en",
                }
            )
            audit[sid] = {
                "source_chunk": info_path.stem,
                "source_index": index,
                "source_file": rec["filename"],
                "source_rate": rate,
                "words": len(words),
                "speakers": sorted({w[2] for w in words}),
                "audio_sha256": sha256_file(dst),
            }
            print(sid, round(duration, 1), len(words), flush=True)
    rows.sort(key=lambda r: r["id"])
    files = {
        "manifest.jsonl": "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        "reference.seglst.json": json.dumps(seglst, ensure_ascii=False, indent=0),
        "reference.rttm": "".join(rttm),
        "reference.uem": "".join(sorted(uem)),
    }
    for name, payload in files.items():
        (out / name).write_text(payload)
    receipt = {
        "dataset": args.condition,
        "kind": "ami-moe",
        "chunks_dir": str(args.chunks_dir),
        "merge_gap_s": args.merge_gap,
        "word_policy": "moe_en full_v1 segmentation_with_spkid words, one SegLST entry per word",
        "sessions": len(rows),
        "hours": round(sum(r["duration"] for r in rows) / 3600, 3),
        "audio": audit,
        "files": {name: sha256_file(out / name) for name in files},
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in receipt.items() if k != "audio"}, indent=1))


# ------------------------------------------------------------------ isolation audit


def ami_meeting(sid: str) -> str | None:
    m = re.search(r"([A-Z]{2}\d{4})[a-z]?", sid)
    return m[1] if m else None


def isolation(args):
    def load(spec):
        name, path = spec.split("=", 1)
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        return name, rows

    train = dict(load(s) for s in args.train)
    evals = dict(load(s) for s in args.eval)
    report = {"train": {k: len(v) for k, v in train.items()}, "eval": {k: len(v) for k, v in evals.items()}, "overlaps": []}
    eval_ids = {(k, r["id"]) for k, rows in evals.items() for r in rows}
    eval_meetings = {ami_meeting(r["id"]): k for k, rows in evals.items() for r in rows if ami_meeting(r["id"])}
    for name, rows in train.items():
        for r in rows:
            for ek, eid in eval_ids:
                if r["id"] == eid:
                    report["overlaps"].append({"train": name, "id": r["id"], "eval": ek, "kind": "id"})
            m = ami_meeting(r["id"]) if name.startswith("ami") else None
            if m and m in eval_meetings:
                report["overlaps"].append({"train": name, "id": r["id"], "eval": eval_meetings[m], "kind": "ami_meeting"})
    if args.hash_audio:
        hashes = {}
        for k, rows in evals.items():
            for r in rows:
                p = Path(r["audio_path"])
                if p.exists():
                    hashes[sha256_file(p)] = (k, r["id"])
        report["eval_hashed"] = len(hashes)
        hashed = 0
        for name, rows in train.items():
            for r in rows:
                h = sha256_file(r["audio_path"])
                hashed += 1
                if h in hashes:
                    report["overlaps"].append({"train": name, "id": r["id"], "eval": hashes[h], "kind": "audio_sha256"})
        report["train_hashed"] = hashed
    report["ok"] = not report["overlaps"]
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1)[:3000])
    if not report["ok"]:
        raise SystemExit("isolation check failed")


# ------------------------------------------------------------------ trajectories


def load_reference(dataset_dir: Path):
    """``{session: (segments [(a, b, spk)], words [(a, b, spk, text)])}`` from RTTM + SegLST."""
    segs, words = {}, {}
    for line in (dataset_dir / "reference.rttm").read_text().splitlines():
        p = line.split()
        if p and p[0] == "SPEAKER":
            a, d = float(p[3]), float(p[4])
            segs.setdefault(p[1], []).append((a, a + d, p[7]))
    for s in json.loads((dataset_dir / "reference.seglst.json").read_text()):
        text = " ".join(TAG_RE.sub(" ", s["words"]).split())
        if text:
            words.setdefault(s["session_id"], []).append((s["start_time"], s["end_time"], s["speaker"], text))
    return segs, words


def split_session(n_windows: int, ks: list[int], rng: random.Random) -> list[tuple[int, int]]:
    """Consecutive (start, K) groups tiling ``n_windows``; the tail group keeps >= 2 windows when possible."""
    out, s = [], 0
    while n_windows - s >= min(ks):
        k = rng.choice([k for k in ks if k <= n_windows - s])
        out.append((s, k))
        s += k
    return out


_TRAJ = {}


def _traj_init(args, ref_segs, ref_words, threads):
    import torch

    from .speaker_link import CamPP

    torch.set_num_threads(threads)
    torch.set_grad_enabled(False)
    _TRAJ.update(args=args, ref_segs=ref_segs, ref_words=ref_words, model=CamPP(args.campplus, args.device))


def _traj_session(job):
    """Replay one session's M3b decode, snapshot the memory before every window and tile it into trajectories."""
    from .format import window_plan
    from .memory import MemoryConfig, SessionMemory, clip_to_window, replay_windows, select_exemplars
    from .rl_traj import snapshot
    from .session_merge import map_path
    from .speaker_link import load_audio

    sid, row, raw = job
    args, model = _TRAJ["args"], _TRAJ["model"]
    remap = [tuple(m.split("=", 1)) for m in args.path_map]
    ks = [int(k) for k in args.k.split(",")]
    rng = random.Random(f"p3v3|{args.data_source}|{args.seed}|{sid}")
    st = {"windows": 0, "checked_states": 0, "exemplar_mismatch": 0, "invalid_m3b_windows": 0}
    if raw.get("mode") != "m3b":
        raise ValueError(f"{sid}: expected an m3b decode, got {raw.get('mode')}")
    plan = window_plan(raw["duration"], raw["window_seconds"])
    windows = sorted(raw["windows"], key=lambda w: w["index"])
    if [(w["offset"], round(w["length"], 3)) for w in windows] != [(o, round(n, 3)) for o, n in plan]:
        # lengths are recorded from the decoded audio; allow <= 2 ms
        if any(abs(w["offset"] - o) > 1e-6 or abs(w["length"] - n) > 2e-3 for w, (o, n) in zip(windows, plan, strict=True)):
            raise ValueError(f"{sid}: window plan differs from the M3b decode")
    wav = load_audio(map_path(raw["audio_path"], remap))
    if abs(len(wav) / SR - raw["duration"]) > 0.05:
        raise ValueError(f"{sid}: audio {len(wav) / SR:.3f} s != M3b duration {raw['duration']}")
    mem = SessionMemory(wav, SR, plan, use_memory=True, config=MemoryConfig.m3b(), embed=model.embed)
    states = []
    for w, m in zip(windows, replay_windows(windows), strict=True):
        states.append(snapshot(mem))
        if mem.history:
            ex, _ = select_exemplars(
                [type(mem.history[0])(a, b, s, "") for a, b, s in states[-1]["history"]], short_fallback=False
            )
            got = [(e.speaker, e.src_start, e.src_end) for e in ex]
            want = [(e["speaker"], e["src_start"], e["src_end"]) for e in w["exemplars"]]
            st["checked_states"] += 1
            if got != want:
                st["exemplar_mismatch"] += 1
                print("EXEMPLAR_MISMATCH", sid, w["index"], got, want, flush=True)
        lo, hi = w["offset"], w["offset"] + w["length"]
        mem.next_global = m.next_global
        mem.segments.extend(m.segments)
        mem.history.extend(clip_to_window(m.segments, lo, hi))
        mem.bank.update(m.segments, lo, hi)
        st["invalid_m3b_windows"] += int(bool(w.get("truncated")))
    rows = []
    for start, k in split_session(len(plan), ks, rng):
        span = (plan[start][0], plan[start + k - 1][0] + plan[start + k - 1][1])
        segs = [
            (round(max(a, span[0] - 1.0), 3), round(min(b, span[1] + 1.0), 3), s)
            for a, b, s in _TRAJ["ref_segs"].get(sid, [])
            if b > span[0] - 1.0 and a < span[1] + 1.0
        ]
        words = [x for x in _TRAJ["ref_words"].get(sid, []) if span[0] <= (x[0] + x[1]) / 2 < span[1]]
        rows.append(
            {
                "traj_id": f"{args.data_source}:{sid}:w{start:03d}k{k}",
                "data_source": args.data_source,
                "session": sid,
                "audio_path": row["audio_path"],
                "start_window": start,
                "windows": [list(plan[i]) for i in range(start, start + k)],
                "state": states[start],
                "ref_segments": segs,
                "ref_words": words,
            }
        )
    st["windows"] = len(plan)
    print(sid, len(plan), "windows", flush=True)
    return sid, rows, st


def trajectories(args):
    import multiprocessing as mp

    dataset_dir = Path(args.dataset_dir)
    manifest = {
        json.loads(line)["id"]: json.loads(line) for line in (dataset_dir / "manifest.jsonl").read_text().splitlines() if line
    }
    ref_segs, ref_words = load_reference(dataset_dir)
    raws = {}
    for path in sorted(Path().glob(args.raw_glob) if not args.raw_glob.startswith("/") else Path("/").glob(args.raw_glob[1:])):
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                raws[r["id"]] = r
    missing = sorted(set(manifest) - set(raws))
    if missing:
        raise ValueError(f"{len(missing)} sessions without M3b output, e.g. {missing[:3]}")
    ks = [int(k) for k in args.k.split(",")]
    jobs = [(sid, manifest[sid], raws[sid]) for sid in sorted(manifest)]
    init = (args, ref_segs, ref_words, args.threads)
    if args.workers <= 1:
        _traj_init(*init)
        results = [_traj_session(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(args.workers, initializer=_traj_init, initargs=init) as pool:
            results = pool.map(_traj_session, jobs, chunksize=1)
    rows, stats = [], {"sessions": 0, "windows": 0, "checked_states": 0, "exemplar_mismatch": 0, "invalid_m3b_windows": 0}
    for _, r, st in sorted(results, key=lambda x: x[0]):
        rows.extend(r)
        stats["sessions"] += 1
        for key, v in st.items():
            stats[key] += v
    random.Random(f"p3v3|order|{args.seed}").shuffle(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    stats.update(
        trajectories=len(rows),
        k_hist={k: sum(len(r["windows"]) == k for r in rows) for k in ks},
        start_at_zero=sum(r["start_window"] == 0 for r in rows),
    )
    Path(str(out) + ".stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    if stats["exemplar_mismatch"]:
        raise SystemExit("compact history does not reproduce the M3b exemplars")


def concat(args):
    """Merge per-dataset trajectory files into one training file (seeded shuffle, unique traj_id)."""
    rows = []
    for path in args.inputs:
        rows.extend(json.loads(line) for line in Path(path).read_text().splitlines() if line.strip())
    ids = [r["traj_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate traj_id across inputs")
    rows.sort(key=lambda r: r["traj_id"])
    random.Random(f"p3v3|concat|{args.seed}").shuffle(rows)
    out = Path(args.out)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    stats = {
        "trajectories": len(rows),
        "by_source": {s: sum(r["data_source"] == s for r in rows) for s in sorted({r["data_source"] for r in rows})},
        "k_hist": {k: sum(len(r["windows"]) == k for r in rows) for k in sorted({len(r["windows"]) for r in rows})},
        "sessions": len({(r["data_source"], r["session"]) for r in rows}),
        "inputs": {p: sha256_file(p) for p in args.inputs},
        "sha256": sha256_file(out),
    }
    Path(str(out) + ".stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ami-moe")
    a.add_argument("--chunks-dir", required=True)
    a.add_argument("--output-dir", required=True)
    a.add_argument("--condition", required=True)
    a.add_argument("--remote-audio-root", required=True)
    a.add_argument("--merge-gap", type=float, default=1.0)
    i = sub.add_parser("isolation")
    i.add_argument("--train", action="append", required=True, help="NAME=manifest.jsonl")
    i.add_argument("--eval", action="append", required=True, help="NAME=manifest.jsonl")
    i.add_argument("--hash-audio", action="store_true")
    i.add_argument("--out", required=True)
    c = sub.add_parser("concat")
    c.add_argument("inputs", nargs="+")
    c.add_argument("--out", required=True)
    c.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("trajectories")
    t.add_argument("--dataset-dir", required=True)
    t.add_argument("--raw-glob", required=True)
    t.add_argument("--data-source", required=True)
    t.add_argument("--campplus", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--k", default="2,3,4")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="cuda")
    t.add_argument("--workers", type=int, default=1, help="parallel session workers (each loads its own CAM++)")
    t.add_argument("--threads", type=int, default=4, help="torch CPU threads per worker")
    t.add_argument("--path-map", action="append", default=[])
    args = p.parse_args(argv)
    {"ami-moe": ami_moe, "isolation": isolation, "trajectories": trajectories, "concat": concat}[args.cmd](args)


if __name__ == "__main__":
    main()
