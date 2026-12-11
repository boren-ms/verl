"""Prepare full-recording meeting test sets for VibeVoice paper reproduction.

Outputs per dataset: a decoder manifest (``manifest.jsonl``), MeetEval SegLST
reference (``reference.seglst.json``), DER reference RTTM and UEM, and a
receipt with SHA256 for every produced file. Audio is the first channel of the
original array recording, kept at its native sample rate as 16-bit PCM WAV; the
official VibeVoice loader resamples it to 24 kHz.

TextGrid sources (AliMeeting far-field, AISHELL-4): one tier per speaker; every
non-empty interval is one reference segment and one RTTM speaker turn. The UEM
spans ``[0, TextGrid xmax]``, the annotated extent.

AMI: reference words come from the AMI manual annotations 1.6.2 (``w``
elements without ``punc``), grouped by the official per-speaker segments. DER
keeps the pyannote words-only RTTM/UEM supplied with ``--ami-rttm-dir``.
"""

import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

NITE = "{http://nite.sourceforge.net/}"


def parse_textgrid(path):
    """Minimal long-format ooTextFile IntervalTier parser: ``(xmax, {tier: [(start, end, text)]})``."""
    raw = Path(path).read_bytes()
    for encoding in ("utf-8-sig", "utf-16"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"Cannot decode {path}")
    lines = [line.strip() for line in text.splitlines()]
    xmax = None
    tiers, tier, interval = {}, None, None
    pending = None  # text value whose closing quote is on a later line (some AISHELL-4 train files)

    def closed(value):  # a quoted value ends at an unpaired closing quote (TextGrid escapes " as "")
        body = value[1:]
        return body.endswith('"') and (len(body) - len(body.rstrip('"'))) % 2 == 1

    for line in lines:
        if pending is not None:
            pending = f"{pending} {line}" if line else pending
            if not closed(pending):
                continue
            line, pending = f"text = {pending}", None
        if xmax is None and line.startswith("xmax ="):
            xmax = float(line.split("=", 1)[1])
        if line.startswith("name ="):
            tier = json.loads(line.split("=", 1)[1].strip())
            if tier in tiers:
                raise ValueError(f"Duplicate tier {tier} in {path}")
            tiers[tier] = []
        elif re.match(r"intervals \[\d+\]:", line):
            interval = {}
        elif interval is not None and line.startswith("xmin ="):
            interval["start"] = float(line.split("=", 1)[1])
        elif interval is not None and line.startswith("xmax ="):
            interval["end"] = float(line.split("=", 1)[1])
        elif interval is not None and line.startswith("text ="):
            value = line.split("=", 1)[1].strip()
            if value.startswith('"') and not closed(value):
                pending = value
                continue
            if not (value.startswith('"') and value.endswith('"') and len(value) >= 2):
                raise ValueError(f"Multi-line or unquoted TextGrid text in {path}: {value[:40]}")
            interval["text"] = value[1:-1].replace('""', '"')
            tiers[tier].append((interval["start"], interval["end"], interval["text"]))
            interval = None
    if pending is not None:
        raise ValueError(f"Unterminated TextGrid text in {path}: {pending[:40]}")
    return xmax, tiers


def sha256_file(path, chunk=1 << 22):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def extract_channel(src, dst, channel=0):
    import soundfile as sf

    data, rate = sf.read(src, dtype="int16", always_2d=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, data[:, channel], rate, subtype="PCM_16")
    return rate, data.shape[1], data.shape[0] / rate


def write_outputs(out, rows, seglst, rttm_lines, uem_lines, extra):
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "manifest.jsonl": "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        "reference.seglst.json": json.dumps(seglst, ensure_ascii=False, indent=0),
        "reference.rttm": "".join(rttm_lines),
        "reference.uem": "".join(uem_lines),
    }
    for name, payload in files.items():
        (out / name).write_text(payload)
    receipt = {
        **extra,
        "sessions": len(rows),
        "hours": round(sum(r["duration"] for r in rows) / 3600, 4),
        "reference_segments": len(seglst),
        "files": {name: sha256_file(out / name) for name in files},
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False))
    return receipt


def prepare_textgrid(args):
    rows, seglst, rttm, uem, audio = [], [], [], [], {}
    pairs = []
    for grid in sorted(Path(args.textgrid_dir).glob("*.TextGrid")):
        session = grid.stem
        wavs = sorted(Path(args.audio_dir).glob(f"{session}*.wav")) + sorted(Path(args.audio_dir).glob(f"{session}*.flac"))
        if len(wavs) != 1:
            raise ValueError(f"Expected one audio file for {session}, found {wavs}")
        pairs.append((session, grid, wavs[0]))
    if not pairs:
        raise ValueError("No TextGrid files found")
    for session, grid, wav in pairs:
        xmax, tiers = parse_textgrid(grid)
        dst = Path(args.output_dir) / "audio" / f"{session}.ch{args.channel}.wav"
        rate, channels, duration = extract_channel(wav, dst, args.channel)
        words = []
        for speaker, intervals in tiers.items():
            for start, end, text in intervals:
                if args.strip_angle_tags:
                    text = " ".join(re.sub(r"<[^<>]*>", " ", text).split())
                if not text.strip():
                    continue
                if not 0 <= start < end:
                    raise ValueError(f"Bad interval {session} {speaker} {start} {end}")
                seglst.append(
                    {"session_id": session, "speaker": speaker, "start_time": start, "end_time": end, "words": text}
                )
                rttm.append(f"SPEAKER {session} 1 {start:.3f} {end - start:.3f} <NA> <NA> {speaker} <NA> <NA>\n")
                words.append((start, text))
        uem.append(f"{session} 1 0.000 {min(xmax, duration):.3f}\n")
        rows.append(
            {
                "id": session,
                "recording_id": session,
                "audio_path": f"{args.remote_audio_root.rstrip('/')}/{dst.name}",
                "duration": duration,
                "condition": args.condition,
                "language": args.language,
                "text": " ".join(t for _, t in sorted(words)),
            }
        )
        audio[session] = {
            "source": str(wav),
            "source_sha256": sha256_file(wav),
            "textgrid": str(grid),
            "textgrid_sha256": sha256_file(grid),
            "audio": dst.name,
            "audio_sha256": sha256_file(dst),
            "sample_rate": rate,
            "source_channels": channels,
            "channel": args.channel,
            "duration_s": duration,
            "textgrid_xmax": xmax,
            "speakers": sorted(tiers),
        }
    return write_outputs(
        Path(args.output_dir), rows, seglst, rttm, uem, {"dataset": args.condition, "kind": "textgrid", "strip_angle_tags": args.strip_angle_tags, "audio": audio}
    )


def ami_segments(manual_dir, meeting):
    """Return SegLST segments for one AMI meeting from words + segments XML."""
    manual_dir = Path(manual_dir)
    out = []
    for seg_file in sorted((manual_dir / "segments").glob(f"{meeting}.*.segments.xml")):
        speaker = seg_file.name.split(".")[1]
        word_root = ET.parse(manual_dir / "words" / f"{meeting}.{speaker}.words.xml").getroot()
        elements = list(word_root)
        index = {el.get(f"{NITE}id"): i for i, el in enumerate(elements)}
        for segment in ET.parse(seg_file).getroot():
            start, end = float(segment.get("transcriber_start")), float(segment.get("transcriber_end"))
            tokens = []
            for child in segment:
                href = child.get("href", "")
                ids = re.findall(r"id\(([^)]+)\)", href)
                if not ids or not href.startswith(f"{meeting}.{speaker}.words.xml"):
                    continue
                lo, hi = index[ids[0]], index[ids[-1]]
                for el in elements[lo : hi + 1]:
                    if el.tag == "w" and el.get("punc") != "true" and (el.text or "").strip():
                        tokens.append(el.text.strip())
            if tokens and end > start:
                out.append(
                    {"session_id": meeting, "speaker": speaker, "start_time": start, "end_time": end, "words": " ".join(tokens)}
                )
    return out


def prepare_ami(args):
    manifest = [json.loads(line) for line in Path(args.ami_manifest).read_text().splitlines() if line.strip()]
    rttm_dir = Path(args.ami_rttm_dir)
    seglst, rttm, uem = [], [], []
    for row in manifest:
        seglst.extend(ami_segments(args.ami_manual_dir, row["id"]))
        rttm.append((rttm_dir / f"{row['id']}.rttm").read_text())
        uem.append((rttm_dir / f"{row['id']}.uem").read_text())
    by_session = {}
    for s in seglst:
        by_session.setdefault(s["session_id"], 0)
        by_session[s["session_id"]] += len(s["words"].split())
    return write_outputs(
        Path(args.output_dir),
        [{**row, "language": "en"} for row in manifest],
        seglst,
        rttm,
        uem,
        {
            "dataset": args.condition,
            "kind": "ami",
            "source_manifest_sha256": sha256_file(args.ami_manifest),
            "reference_words_per_session": by_session,
            "rttm_policy": "pyannote/AMI-diarization-setup words-only RTTM and UEM, unchanged",
            "word_policy": "AMI manual 1.6.2 w elements without punc, grouped by official segments",
        },
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="kind", required=True)
    tg = sub.add_parser("textgrid")
    tg.add_argument("--textgrid-dir", required=True)
    tg.add_argument("--audio-dir", required=True)
    tg.add_argument("--channel", type=int, default=0)
    tg.add_argument("--remote-audio-root", required=True)
    tg.add_argument("--strip-angle-tags", action="store_true", help="Remove <...> annotation markers (AISHELL-4)")
    for p in (tg, sub.add_parser("ami")):
        p.add_argument("--condition", required=True)
        p.add_argument("--output-dir", required=True)
    tg.add_argument("--language", required=True)
    ami = sub.choices["ami"]
    ami.add_argument("--ami-manifest", required=True)
    ami.add_argument("--ami-manual-dir", required=True)
    ami.add_argument("--ami-rttm-dir", required=True)
    args = parser.parse_args(argv)
    receipt = prepare_textgrid(args) if args.kind == "textgrid" else prepare_ami(args)
    print(json.dumps({k: v for k, v in receipt.items() if k not in ("audio", "reference_words_per_session")}, indent=2))


if __name__ == "__main__":
    main()
