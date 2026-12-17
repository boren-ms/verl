"""Session-level CAM++ merging on top of saved M3b outputs (inference only, no decoding).

Two post-processing systems over the same ``details.raw.jsonl`` (``mode`` m3b):

M3c (merge M3b global ids, start from M3b's own clusters):

* unit = (window, global id): the id's speech inside that window minus every other id's
  segments of the same window (``memory.clean_intervals``, as the M3b ``SpeakerBank``);
  only units with >= ``MIN_UNIT_S`` (1 s) are embedded (CAM++, same model/features as M2);
* global-id embedding = duration-weighted mean of its unit embeddings (renormalised);
* average-linkage AHC on cosine similarity between global ids, threshold 0.4;
* cannot-link: two ids that both occur in one window's output never end in one cluster;
* ids without any >= 1 s unit are not clustered and keep their label;
* merge only: an M3b id is never split.
  Map: every global id -> the smallest id of its cluster (``{session: {"S03": "S01", ...}}``).

M2-on-M3b (control, ignores M3b global ids):

* every M3b window's *local* output (prefix segments dropped, times absolute,
  ``memory.local_segments``) is treated as an M1 window, labels ``w{index:03d}_{Sxx}``;
* then exactly the M2 recipe (``speaker_link``): overlap-free speech when >= 1 s else all
  of it, CAM++, cannot-link within a window, average-linkage AHC, threshold 0.4.
  Map: ``{session: {"w000_S01": "spk00", ...}}``.
  The same M2 path also runs on P3-E0d prefix-control rows (``m3b-silence`` / ``m3b-foreign``),
  without ``--out-m3c``.

usage:
  python -m vibevoice_asr.moss.session_merge RAW_GLOB --campplus CKPT [--out-m3c DIR] --out-m2 DIR
      [--path-map /root/data/x=/local/x ...] [--thresholds 0.4,0.3,0.5] [--device cuda]
Writes DIR/embeddings.npz, DIR/units.json, DIR/speaker_map.thr{t}.json and (M3c) DIR/merges.thr{t}.json.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .convert import read_raw
from .format import Segment, window_prefix
from .format_fallback import local_windows
from .memory import clean_intervals, global_index, replay_windows
from .prefix_control import CONTROL_MODES
from .speaker_link import SR, CamPP, constrained_ahc_sets, load_audio, speaker_intervals_from_segments

MIN_UNIT_S = 1.0
THRESHOLD = 0.4


def m3c_units(windows: list[dict]) -> tuple[list[dict], dict[str, set]]:
    """Units of one M3b session and the windows each global id occurs in.

    Returns (units ``[{"window", "global", "intervals", "seconds"}]`` for every (window, id) of
    the mapped output, ``{global id: {window indices}}``).
    """
    units, occurs = [], {}
    for w, m in zip(sorted(windows, key=lambda w: w["index"]), replay_windows(windows), strict=True):
        lo, hi = w["offset"], w["offset"] + w["length"]
        for g in sorted({s.speaker for s in m.segments}, key=global_index):
            occurs.setdefault(g, set()).add(w["index"])
            ivs = clean_intervals(m.segments, g, lo, hi)
            units.append({"window": w["index"], "global": g, "intervals": ivs, "seconds": sum(b - a for a, b in ivs)})
    return units, occurs


def global_embeddings(units: list[dict], embs: list[np.ndarray | None]) -> dict[str, np.ndarray]:
    """Duration-weighted mean (renormalised) of the unit embeddings of every global id.

    ``embs[k]`` is the unit's unit-norm embedding or ``None`` (unit shorter than ``MIN_UNIT_S``).
    Ids without any embedded unit are absent.
    """
    acc, weight = {}, {}
    for u, e in zip(units, embs, strict=True):
        if e is None:
            continue
        acc[u["global"]] = acc.get(u["global"], 0.0) + u["seconds"] * np.asarray(e, np.float64)
        weight[u["global"]] = weight.get(u["global"], 0.0) + u["seconds"]
    out = {}
    for g, v in acc.items():
        v = v / weight[g]
        out[g] = v / (np.linalg.norm(v) + 1e-9)
    return out


def merge_globals(
    gemb: dict[str, np.ndarray], occurs: dict[str, set], threshold: float
) -> tuple[dict[str, str], list[dict]]:
    """M3c clustering of global ids. Returns ({id: merged id} for every id in ``occurs``, merge log)."""
    ids = sorted(gemb, key=global_index)
    mapping = {g: g for g in occurs}
    if not ids:
        return mapping, []
    e = np.stack([gemb[g] for g in ids])
    labels, log = constrained_ahc_sets(e @ e.T, [occurs[g] for g in ids], threshold)
    clusters = {}
    for g, c in zip(ids, labels, strict=True):
        clusters.setdefault(c, []).append(g)
    for members in clusters.values():
        root = min(members, key=global_index)
        for g in members:
            mapping[g] = root
    log = [{"a": [ids[i] for i in r["a"]], "b": [ids[i] for i in r["b"]], "sim": round(r["sim"], 4)} for r in log]
    return mapping, log


def m2_windows(windows: list[dict]) -> list[tuple[int, float, float, list[Segment]]]:
    """M3b local outputs as M1 windows ``(index, lo, hi, segments labelled w{index}_{Sxx})``."""
    out = []
    for w, segments in local_windows(windows):
        pre = window_prefix(w["index"])
        segs = [Segment(s.start, s.end, pre + s.speaker, s.text) for s in segments]
        out.append((w["index"], w["offset"], w["offset"] + w["length"], segs))
    return out


def m2_cluster(labels, groups, embs, threshold):
    """The M2 recipe on given unit embeddings (NaN rows never merge). Returns {label: spkNN}."""
    if not labels:
        return {}
    e = np.stack(embs)
    valid = ~np.isnan(e).any(axis=1)
    sim = np.where(np.outer(valid, valid), np.nan_to_num(e) @ np.nan_to_num(e).T, -1.0)
    lab, _ = constrained_ahc_sets(sim, [{g} for g in groups], threshold)
    return {label: f"spk{c:02d}" for label, c in zip(labels, lab, strict=True)}


def map_path(path: str, remap: list[tuple[str, str]]) -> str:
    for a, b in remap:
        path = re.sub(a, b, path) if a.startswith("^") else path.replace(a, b)
    return path


def chunk(wav: np.ndarray, ivs) -> np.ndarray:
    pieces = [wav[int(round(a * SR)) : int(round(b * SR))] for a, b in ivs]
    return np.concatenate(pieces).astype(np.float32) if pieces else np.zeros(0, np.float32)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw_glob")
    p.add_argument("--campplus", required=True)
    p.add_argument("--out-m3c", type=Path, help="omit to run only the M2 path (required for m3b rows)")
    p.add_argument("--out-m2", type=Path, required=True)
    p.add_argument("--path-map", action="append", default=[], help="OLD=NEW; OLD starting with ^ is a regex")
    p.add_argument("--thresholds", default="0.4,0.3,0.5")
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    remap = [tuple(m.split("=", 1)) for m in args.path_map]
    thresholds = [float(t) for t in args.thresholds.split(",")]
    model = CamPP(args.campplus, args.device)
    for d in (args.out_m3c, args.out_m2):
        if d is not None:
            d.mkdir(parents=True, exist_ok=True)
    c_store, c_meta, m_store, m_meta = {}, {}, {}, {}
    for row in read_raw(args.raw_glob):
        if row.get("mode") not in ("m3b", *CONTROL_MODES):
            raise ValueError(f"{row['id']}: expected an m3b or prefix-control row, got {row.get('mode')}")
        if args.out_m3c is not None and row["mode"] != "m3b":
            raise ValueError(f"{row['id']}: M3c needs m3b rows (use --out-m2 only for {row['mode']})")
        if args.out_m3c is not None and any("format_fallback" in window for window in row["windows"]):
            raise ValueError("format fallback supports M2 only; omit --out-m3c")
        wav = load_audio(map_path(row["audio_path"], remap))
        if abs(len(wav) / SR - row["duration"]) > 0.05:
            raise ValueError(f"{row['id']}: audio {len(wav) / SR:.3f} s != row duration {row['duration']}")
        # M3c units
        units, occurs = m3c_units(row["windows"]) if args.out_m3c is not None else ([], {})
        embs = [model.embed(chunk(wav, u["intervals"])) if u["seconds"] >= MIN_UNIT_S else None for u in units]
        c_store[row["id"]] = (
            np.stack([e if e is not None else np.full(192, np.nan, np.float32) for e in embs])
            if units
            else np.zeros((0, 192), np.float32)
        )
        c_meta[row["id"]] = {
            "units": [{"window": u["window"], "global": u["global"], "seconds": u["seconds"]} for u in units],
            "occurs": {g: sorted(v) for g, v in occurs.items()},
        }
        # M2-on-M3b units (the M2 recipe, incl. its 0.1 s embedding floor)
        intervals = speaker_intervals_from_segments(m2_windows(row["windows"]))
        labels = sorted(intervals)
        membs, groups, secs = [], [], []
        for label in labels:
            win, ivs = intervals[label]
            c = chunk(wav, ivs)
            secs.append(len(c) / SR)
            groups.append(win)
            membs.append(model.embed(c) if len(c) >= int(0.1 * SR) else np.full(192, np.nan, np.float32))
        m_store[row["id"]] = np.stack(membs) if membs else np.zeros((0, 192), np.float32)
        m_meta[row["id"]] = {"labels": labels, "groups": groups, "seconds": secs}
        print(row["id"], len(occurs), "global ids,", len(units), "units,", len(labels), "local speakers", flush=True)
    if args.out_m3c is not None:
        np.savez(args.out_m3c / "embeddings.npz", **c_store)
        (args.out_m3c / "units.json").write_text(json.dumps(c_meta, indent=1))
    np.savez(args.out_m2 / "embeddings.npz", **m_store)
    (args.out_m2 / "units.json").write_text(json.dumps(m_meta, indent=1))
    for thr in thresholds:
        maps, merges = {}, {}
        for sid, meta in c_meta.items():
            embs = [None if np.isnan(e).any() else e for e in c_store[sid]]
            gemb = global_embeddings(meta["units"], embs)
            occurs = {g: set(v) for g, v in meta["occurs"].items()}
            maps[sid], merges[sid] = merge_globals(gemb, occurs, thr)
            merges[sid] = {"log": merges[sid], "no_embedding": sorted(set(occurs) - set(gemb), key=global_index)}
        if args.out_m3c is not None:
            (args.out_m3c / f"speaker_map.thr{thr:g}.json").write_text(json.dumps(maps, indent=1))
            (args.out_m3c / f"merges.thr{thr:g}.json").write_text(json.dumps(merges, indent=1))
        mmaps = {sid: m2_cluster(m["labels"], m["groups"], list(m_store[sid]), thr) for sid, m in m_meta.items()}
        (args.out_m2 / f"speaker_map.thr{thr:g}.json").write_text(json.dumps(mmaps, indent=1))
        print(
            "threshold",
            thr,
            "M3c mean ids",
            np.mean([len(set(v.values())) for v in maps.values()]),
            "M2-on-M3b mean ids",
            np.mean([len(set(v.values())) for v in mmaps.values()]),
            flush=True,
        )


if __name__ == "__main__":
    main()
