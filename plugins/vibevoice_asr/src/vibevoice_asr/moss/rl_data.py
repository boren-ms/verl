"""Export legacy trajectory rows to the long-audio ASR JSONL contract, without decoding audio."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

MAX_REF_CONTEXT_S = 2.0

FIELDS = {
    "id",
    "language",
    "audio_length",
    "audio_path",
    "text",
    "segments",
    "source",
    "session",
    "offset",
    "speaker_map",
}


def validate_row(row):
    """Reject old-format rows, invalid selectors, and inconsistent speaker metadata."""
    if set(row) != FIELDS:
        raise ValueError(f"Invalid v2 fields: missing={FIELDS - set(row)}, extra={set(row) - FIELDS}")
    paths = row["audio_path"]
    if isinstance(paths, str):
        # Single-window rows: one input, semicolon-joined sources concatenated in order (load_audio).
        paths = paths.split(";")
    if not isinstance(paths, list) or not paths:
        raise ValueError("audio_path must be a nonempty list or string")
    for path in paths:
        source, separator, selector = path.rpartition("#")
        if not separator or not source or "?" in source:
            raise ValueError("Audio references must have range selectors and no credentials")
        start, end = selector.split(":")
        if not start.endswith("%") or not end.endswith("%"):
            raise ValueError("Expected percentage audio selectors")
        if not 0 <= float(start[:-1]) < float(end[:-1]) <= 100:
            raise ValueError("Invalid percentage range")
    if not math.isfinite(row["audio_length"]) or row["audio_length"] <= 0:
        raise ValueError("audio_length must be finite and positive")
    for item in row["segments"]:
        if set(item) != {"start", "end", "speaker", "text"}:
            raise ValueError("Invalid segment fields")
        if not math.isfinite(item["start"]) or not math.isfinite(item["end"]) or item["end"] <= item["start"]:
            raise ValueError("Invalid reference interval")
        if item["speaker"] not in row["speaker_map"]:
            raise ValueError("Reference speaker missing from speaker_map")
    if any("<" in speaker or ">" in speaker for speaker in row["speaker_map"].values()):
        raise ValueError("Original speaker labels must not contain angle brackets")


def convert_row(row, session):
    """Use full-session fine references when available, preserving boundary context for DER."""
    windows = row["windows"]
    offset = float(windows[0][0])
    stop = float(windows[-1][0] + windows[-1][1])
    duration = float(session["duration"])
    path = session["audio_path"]
    if "?" in path or "#" in path:
        raise ValueError("Session audio_path must be a credential-free unsliced path")
    previous_end = offset
    audio_paths = []
    for start, length in windows:
        end = start + length
        if abs(start - previous_end) > 1e-6 or not 0 <= start < end <= duration + 1e-3:
            raise ValueError("Trajectory windows must be contiguous and inside the session")
        audio_paths.append(f"{path}#{100 * start / duration:.15g}%:{100 * min(end, duration) / duration:.15g}%")
        previous_end = end
    raw_words = session.get("words", row["ref_words"])
    words = []
    for speaker in sorted({item[2] for item in raw_words}):
        chain = []
        chain_end = -math.inf
        for item in sorted((item for item in raw_words if item[2] == speaker), key=lambda item: item[:2]):
            if chain and item[0] - chain_end > MAX_REF_CONTEXT_S:
                if chain_end > offset - MAX_REF_CONTEXT_S and chain[0][0] < stop + MAX_REF_CONTEXT_S:
                    words.extend(chain)
                chain = []
                chain_end = -math.inf
            chain.append(item)
            chain_end = max(chain_end, item[1])
        if chain and chain_end > offset - MAX_REF_CONTEXT_S and chain[0][0] < stop + MAX_REF_CONTEXT_S:
            words.extend(chain)
    words.sort(key=lambda item: item[:2])
    speakers = {}
    ordered = [item for item in words if offset <= (item[0] + item[1]) / 2 < stop]
    ordered.extend(item for item in words if not offset <= (item[0] + item[1]) / 2 < stop)
    for start, end, speaker, text in ordered:
        speakers.setdefault(str(speaker), f"S{len(speakers) + 1:02d}")
    segments = [
        {"start": start - offset, "end": end - offset, "speaker": speakers[str(speaker)], "text": text}
        for start, end, speaker, text in words
    ]
    visible = [item for item in segments if 0 <= (item["start"] + item["end"]) / 2 < stop - offset]
    result = {
        "id": row["traj_id"],
        "language": session["language"],
        "audio_length": round(stop - offset, 9),
        "audio_path": audio_paths,
        "text": "".join(
            "[{start:.2f}][{speaker}]{text}[{end:.2f}]".format(
                **{**item, "start": max(0.0, item["start"]), "end": min(stop - offset, item["end"])}
            )
            for item in visible
        ),
        "segments": segments,
        "source": row["data_source"],
        "session": row["session"],
        "offset": offset,
        "speaker_map": {value: key.replace("<", "").replace(">", "") for key, value in speakers.items()},
    }
    validate_row(result)
    return result


def silence_cuts(words, duration, *, window_s=600.0, search_s=30.0, min_tail_s=300.0):
    """Training cut points near every multiple of ``window_s`` where no reference speaker talks.

    Speech is marked on 10 ms frames from ``floor(start)`` to ``ceil(end)`` inclusive (so float
    noise in the annotation times never leaves a sliver of a segment on the far side). Within
    ``search_s`` of each target the nearest silent frame wins (earlier on ties); without one, the
    frame with the fewest active speakers, then the nearest. A target leaving less than
    ``min_tail_s`` to the end is dropped, so that remainder joins the previous window. The tail
    rule looks at the nominal target, not the chosen cut, so an actual last window can be up to
    ``search_s`` shorter than ``min_tail_s`` and a merged one up to ``window_s + min_tail_s +
    search_s`` long (930 s by default; the exported data spans 300.66-905.13 s). Returns
    ``(cuts, fallbacks)``, cuts from 0 to ``duration``.
    Uses the reference, so it is for training data only (evaluation cuts at fixed multiples).
    """
    import numpy as np

    frames = int(math.ceil(duration * 100)) + 2
    by_speaker = {}
    for a, b, speaker, *_ in words:
        if b > a:
            by_speaker.setdefault(str(speaker), []).append((a, b))
    active = np.zeros(frames, np.int32)
    for spans in by_speaker.values():
        mask = np.zeros(frames, bool)
        for a, b in spans:
            mask[max(0, int(math.floor(a * 100))) : min(frames, int(math.ceil(b * 100)) + 1)] = True
        active += mask
    cuts, fallbacks, target = [0.0], 0, window_s
    while target < duration - 1e-6 and duration - target >= min_tail_s:
        center = int(round(target * 100))
        lo = max(int(round(cuts[-1] * 100)) + 1, center - int(round(search_s * 100)), 1)
        hi = min(center + int(round(search_s * 100)), int(math.floor(duration * 100)) - 1)
        candidates = np.arange(lo, hi + 1)
        best = int(candidates[np.lexsort((candidates, np.abs(candidates - center), active[candidates]))[0]])
        fallbacks += int(active[best] > 0)
        cuts.append(best / 100)
        target += window_s
    cuts.append(float(duration))
    return cuts, fallbacks


def session_rows(source, session_id, session, *, window_s=600.0, search_s=30.0, min_tail_s=300.0):
    """Cut one training session at reference silences near every ``window_s``; one v2 row per window.

    Segments lie inside ``[0, audio_length]`` relative to the selected audio and are sorted by
    (start, end). An item crossing a cut is clipped on both sides; its text stays only in the window
    holding the item's midpoint (the other piece has empty text). Speaker labels follow first
    appearance in the window. Returns ``(rows, stats)`` with the number of cut items and fallbacks.
    """
    duration = float(session["duration"])
    path = session["audio_path"]
    if "?" in path or "#" in path:
        raise ValueError("Session audio_path must be a credential-free unsliced path")
    words = sorted((float(a), float(b), str(spk), text) for a, b, spk, text in session["words"])
    cuts, fallbacks = silence_cuts(words, duration, window_s=window_s, search_s=search_s, min_tail_s=min_tail_s)
    rows, cut_items = [], 0
    for index, (a, b) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
        pieces = []
        for start, end, speaker, text in words:
            if end <= a or start >= b:
                continue
            clipped = start < a or end > b
            cut_items += int(clipped and start >= a)  # count each crossing item once (its left piece)
            keep = a <= (start + end) / 2 < b
            pieces.append((round(max(start, a) - a, 6), round(min(end, b) - a, 6), speaker, text if keep else ""))
        pieces.sort(key=lambda item: (item[0], item[1]))
        speakers = {}
        for _, _, speaker, _ in pieces:
            speakers.setdefault(speaker, f"S{len(speakers) + 1:02d}")
        length = round(b - a, 9)
        segments = [
            {"start": start, "end": end, "speaker": speakers[speaker], "text": text}
            for start, end, speaker, text in pieces
        ]
        assert all(0 <= s["start"] < s["end"] <= length + 1e-6 for s in segments)
        assert all(
            (x["start"], x["end"]) <= (y["start"], y["end"]) for x, y in zip(segments, segments[1:], strict=False)
        )
        row = {
            "id": f"{source}:{session_id}:t{index:03d}",
            "language": session["language"],
            "audio_length": length,
            "audio_path": f"{path}#{100 * a / duration:.15g}%:{100 * b / duration:.15g}%",
            "text": "".join(
                "[{start:.2f}][{speaker}]{text}[{end:.2f}]".format(**item) for item in segments if item["text"]
            ),
            "segments": segments,
            "source": source,
            "session": session_id,
            "offset": a,
            "speaker_map": {value: key.replace("<", "").replace(">", "") for key, value in speakers.items()},
        }
        validate_row(row)
        rows.append(row)
    return rows, {"cut_items": cut_items, "items": len(words), "fallbacks": fallbacks}


def open_text(path, mode="r"):
    if "://" in str(path):
        import blobfile as bf

        return bf.BlobFile(str(path), mode)
    return open(path, mode, encoding="utf-8")


def read_jsonl(path):
    with open_text(path) as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def export(input_path, output_path, sessions):
    digest, sources, session_ids, identifiers, count = hashlib.sha256(), Counter(), set(), set(), 0
    windows_by_source = Counter()
    input_digest = hashlib.sha256()
    with open_text(input_path) as source, open_text(output_path, "w") as target:
        for line in source:
            input_digest.update(line.encode("utf-8"))
            if not line.strip():
                continue
            old = json.loads(line)
            key = (old["data_source"], old["session"])
            converted = convert_row(old, sessions[key])
            if converted["id"] in identifiers:
                raise ValueError("Duplicate trajectory id")
            identifiers.add(converted["id"])
            payload = json.dumps(converted, ensure_ascii=False, separators=(",", ":")) + "\n"
            target.write(payload)
            digest.update(payload.encode("utf-8"))
            sources[key[0]] += 1
            windows_by_source[key[0]] += len(converted["audio_path"])
            session_ids.add(key)
            count += 1
    return {
        "input_sha256": input_digest.hexdigest(),
        "sha256": digest.hexdigest(),
        "rows": count,
        "sessions": len(session_ids),
        "by_source": dict(sources),
        "sessions_by_source": dict(Counter(source for source, _ in session_ids)),
        "windows_by_source": dict(windows_by_source),
        "output": str(output_path),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument(
        "--sessions", required=True, help="JSONL: source, session, audio_path, duration, language, optional words"
    )
    parser.add_argument("--receipt", required=True)
    args = parser.parse_args(argv)
    sessions = {(row["source"], row["session"]): row for row in read_jsonl(args.sessions)}
    receipt = export(args.input, args.output, sessions)
    Path(args.receipt).write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
