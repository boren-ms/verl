"""Turn ``details.raw.jsonl`` (from ``moss.decode``) into scorer-ready ``details.jsonl``.

usage:
  python -m vibevoice_asr.moss.convert RAW_GLOB OUT.jsonl [--speaker-map MAP.json]

Each output row has ``id``, ``raw_response`` (VibeVoice-format JSON array),
``truncated`` (always False: the converted JSON is complete; the MOSS-side
truncation is kept in ``moss_truncated``), plus diagnostics: ``moss_truncated``
(any window hit the token cap), ``moss_loop`` (repetition detector fired in any
window), ``n_windows``, ``generated_tokens``, ``generate_s``, ``duration``.
Whole-session rows (one window at offset 0) keep the model's ``Sxx`` labels.
Windowed rows get ``w{index}_Sxx`` labels unless a speaker map is given.
M3/M3b rows (``mode`` ``m3``/``m3b``, from ``moss.window_decode``) get the global labels
recomputed by ``memory.replay`` (checked against the labels recorded online). A speaker map
for such rows (``moss.session_merge``) is either keyed by global labels ``Sxx`` (M3c: applied
to the replayed global labels) or by ``w{index}_Sxx`` local labels (M2-on-M3b: every window's
local output, prefix dropped, is relabelled as in M2); a label missing from the map is an error.
P3-E0d prefix-control rows (``m3b-silence`` / ``m3b-foreign``, ``moss.prefix_control``) are M3b-shaped
rows without exemplars and are converted the same way (M2 maps keyed by local labels).
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

from .format import Segment, fill_gaps, has_loop, merge_windows, parse_moss, to_vibevoice_json, window_prefix
from .format_fallback import local_windows
from .memory import replay
from .prefix_control import CONTROL_MODES


def convert_row(raw_row: dict, speaker_map: dict[str, str] | None = None, fill_gap_s: float = 0.0) -> dict:
    windows = raw_row["windows"]
    has_fallback = any("format_fallback" in window for window in windows)
    if has_fallback and (speaker_map is None or any(not key.startswith("w") for key in speaker_map)):
        raise ValueError("format fallback requires a local-unit M2 speaker map")
    if raw_row.get("mode") in ("m3", "m3b", *CONTROL_MODES):
        if speaker_map is None:
            segments = replay(windows)
        elif all(k.startswith("w") for k in speaker_map):  # M2-on-M3b: local labels
            segments = []
            for w, window_segments in local_windows(windows):
                pre = window_prefix(w["index"])
                segments += [Segment(s.start, s.end, speaker_map[pre + s.speaker], s.text) for s in window_segments]
        elif all(k.startswith("S") for k in speaker_map):  # M3c: global labels
            segments = [Segment(s.start, s.end, speaker_map[s.speaker], s.text) for s in replay(windows)]
        else:
            raise ValueError(f"speaker map mixes local and global labels: {sorted(speaker_map)[:4]}")
    elif raw_row.get("window_seconds", 0) == 0:
        assert len(windows) == 1 and windows[0]["offset"] == 0
        segments = parse_moss(windows[0]["raw"])
    else:
        segments = merge_windows(windows, speaker_map)
    segments = fill_gaps(segments, fill_gap_s)
    return {
        "id": raw_row["id"],
        "raw_response": to_vibevoice_json(segments),
        "truncated": False,
        "moss_truncated": any(w["truncated"] for w in effective_windows(windows)),
        "moss_loop": any(has_loop(w["raw"]) for w in effective_windows(windows)),
        "n_windows": len(effective_windows(windows)),
        "n_segments": len(segments),
        "n_speakers": len({s.speaker for s in segments}),
        "generated_tokens": sum(w["generated_tokens"] for w in windows)
        + sum(w["generated_tokens"] for parent in windows for w in parent.get("format_fallback", []))
        # loop guard: the replaced (re-decoded) windows were generated too
        + sum(w["generated_tokens"] for w in (raw_row.get("loop_guard") or {}).get("replaced", [])),
        "generate_s": raw_row["generate_s"],
        "duration": raw_row["duration"],
    }


def effective_windows(windows):
    return [child for window in windows for child in window.get("format_fallback", [window])]


def read_raw(pattern: str) -> list[dict]:
    rows = {}
    for path in sorted(glob.glob(pattern)):
        for line in Path(path).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if row["id"] in rows:
                    raise ValueError(f"duplicate session {row['id']} in {path}")
                rows[row["id"]] = row
    return [rows[k] for k in sorted(rows)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw_glob")
    p.add_argument("out", type=Path)
    p.add_argument("--speaker-map", type=Path, help="JSON {session: {w000_S01: global_label}} (M2)")
    p.add_argument(
        "--fill-gap-seconds",
        type=float,
        default=0.0,
        help="merge consecutive same-speaker segments closer than this (0 = off)",
    )
    args = p.parse_args(argv)
    maps = json.loads(args.speaker_map.read_text()) if args.speaker_map else {}
    rows = [
        convert_row(r, maps[r["id"]] if args.speaker_map else None, args.fill_gap_seconds)
        for r in read_raw(args.raw_glob)
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{len(rows)} sessions -> {args.out}")


if __name__ == "__main__":
    main()
