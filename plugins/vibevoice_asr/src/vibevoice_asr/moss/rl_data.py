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


def session_rows(source, session_id, session, *, window_s=600.0, min_tail_s=300.0):
    """Cut one session into non-overlapping long windows, one v2 row each (``convert_row`` rule).

    Windows start at 0 s every ``window_s``; a last remainder shorter than ``min_tail_s``
    joins the previous window (``format.window_plan``). Each row keeps the v2 reference
    rule (whole same-speaker chains touching the window's 2 s surroundings), speaker
    labels in window order, times relative to the window start, and a string
    ``audio_path`` (the window's percentage selector).
    """
    from .format import window_plan

    rows = []
    for index, (offset, length) in enumerate(window_plan(float(session["duration"]), window_s, min_tail_s)):
        legacy = {
            "traj_id": f"{source}:{session_id}:t{index:03d}",
            "data_source": source,
            "session": session_id,
            "windows": [[offset, length]],
            "ref_words": [],
        }
        row = convert_row(legacy, session)
        (row["audio_path"],) = row["audio_path"]
        validate_row(row)
        rows.append(row)
    return rows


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
