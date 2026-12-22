# Copyright 2026 Individual Contributor: Bo Ren
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prepare internal DAIS-2 mixed mono manifests using the pinned official policies."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlsplit

from scripts.dais2.score_rttm import toolkit_provenance

LANGUAGES = "ar bn de en es fr hi id it ja ko mr pt ru ta te th tl tr vi zh".split()


def write_jsonl(destination, rows):
    """Write UTF-8 records without accepting nonfinite JSON numbers."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def overlap_bucket(fraction):
    """Apply the published half-open overlap bins."""
    if isinstance(fraction, bool) or not isinstance(fraction, int | float) or not 0 <= fraction <= 1:
        raise ValueError("clip_overlap_frac must be a fraction in [0, 1]")
    return "low" if fraction < 0.1 else "medium" if fraction < 0.2 else "high"


def rttm_rows(identifier, segments):
    """Render exact forced-word activity as mono RTTM in seconds."""
    return [
        f"SPEAKER {identifier} 1 {segment.start_s:.9f} {segment.end_s - segment.start_s:.9f} "
        f"<NA> <NA> {segment.speaker} <NA> <NA>\n"
        for segment in segments
    ]


def reference_record(clip, reference):
    """Keep the distinct official timing and speaker-count references."""
    return {
        "id": clip.clip_id,
        "language": reference.language,
        "duration_s": reference.evaluation_duration_s,
        "text_by_speaker": reference.text_by_speaker,
        "mixed_text": reference.mixed_text,
        "speaker_count_segments": [asdict(segment) for segment in reference.speaker_count_timeline],
        "forced_segments": [asdict(segment) for segment in reference.forced_timeline],
        "pseudo_segments": reference.pseudo_segments,
        "transcript_segments": [
            {"speaker": segment.channel.removeprefix("ch"), "text": segment.text} for segment in clip.transcript
        ]
        if clip.transcript
        else [
            {"speaker": channel.removeprefix("ch"), "text": " ".join(word.text for word in segment.words)}
            for channel, segments in sorted(clip.word_alignments.items())
            for segment in segments
        ],
    }


def validate_clip(clip):
    """Reject nonpublic clips, unexpected channels, and inconsistent release labels."""
    if clip.language not in LANGUAGES or clip.metadata.get("benchmark_set") != "public":
        raise ValueError(f"not an expected public clip: {clip.clip_id}")
    if clip.metadata.get("version") not in {"v1", "v2"}:
        raise ValueError(f"missing release version: {clip.clip_id}")
    if set(clip.audio) != {"ch1", "ch2"}:
        raise ValueError(f"expected two source channels: {clip.clip_id}")
    bucket = overlap_bucket(clip.metadata["clip_overlap_frac"])
    if bucket != clip.metadata["overlap_type"].lower():
        raise ValueError(f"inconsistent overlap label: {clip.clip_id}")
    return bucket


def prepare(source, destination, blob_prefix):
    """Mix sequentially on CPU and write both portable and node-local manifests."""
    from dai_asr_i18n.audio.mixing import build_mono_mix, mono_mix_manifest
    from dai_asr_i18n.datasets.validation import load_selection, verify_clip_assets
    from dai_asr_i18n.evaluation.connector import reference_from_clip

    prefix = urlsplit(blob_prefix)
    if (
        prefix.scheme != "az"
        or not prefix.netloc
        or not prefix.path.strip("/")
        or prefix.username is not None
        or prefix.password is not None
        or "?" in blob_prefix
        or "#" in blob_prefix
        or "%" in blob_prefix
        or "\\" in blob_prefix
        or any(character.isspace() for character in blob_prefix)
    ):
        raise ValueError("blob prefix must be a credential-free az://account/container/path")
    provenance = toolkit_provenance()
    selection = load_selection(source)
    if {clip.language for clip in selection.clips} != set(LANGUAGES):
        raise ValueError("selection must contain exactly the 21 public languages")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("destination must be empty to avoid mixing revisions")
    for clip in selection.clips:
        validate_clip(clip)
    files_checked, total_bytes = verify_clip_assets(source, selection.clips)
    grouped = defaultdict(list)
    audio_root = destination / "audio"
    audio_root.mkdir(parents=True, exist_ok=True)
    audio_hashes = []
    for clip in selection.clips:
        reference = reference_from_clip(clip)
        if not reference.forced_timeline:
            raise ValueError(f"empty forced-word reference: {clip.clip_id}")
        mixture = build_mono_mix(source / clip.audio["ch1"].path, source / clip.audio["ch2"].path)
        if clip.mono_mix_sha256 is not None and mixture.sha256 != clip.mono_mix_sha256:
            raise ValueError(f"official mono mix checksum mismatch: {clip.clip_id}")
        audio_file = audio_root / f"{clip.clip_id}.wav"
        audio_file.write_bytes(mixture.wav_bytes)
        audio_hashes.append(f"{mixture.sha256}  audio/{audio_file.name}\n")
        words = [
            {
                "session_id": clip.clip_id,
                "speaker": channel.removeprefix("ch"),
                "start_time": word.start_s,
                "end_time": word.end_s,
                "words": word.text,
            }
            for channel, segments in sorted(clip.word_alignments.items())
            for segment in segments
            for word in segment.words
        ]
        words.sort(key=lambda word: (word["start_time"], word["speaker"]))
        row = {
            "id": clip.clip_id,
            "audio_path": f"{blob_prefix.rstrip(chr(47))}/audio/{audio_file.name}",
            "text": reference.mixed_text,
            "language": clip.language,
            "language_code": clip.language,
            "data_source": "dais2-public",
            "validation_role": "test",
            "decoding_mode": "offline",
            "version": clip.metadata["version"],
            "overlap_type": validate_clip(clip),
            "clip_overlap_frac": clip.metadata["clip_overlap_frac"],
            "n_speakers": len({segment.speaker for segment in reference.speaker_count_timeline}),
            "duration_s": mixture.duration_s,
            "duration": mixture.duration_s,
            "evaluation_duration_s": reference.evaluation_duration_s,
            "audio_sha256": mixture.sha256,
            "source_audio_sha256": {channel: asset.sha256 for channel, asset in clip.audio.items()},
            "dataset_revision": selection.resolved_revision,
            "mono_mix_policy": mixture.policy,
            "reference_text_source": "transcript" if clip.transcript else "word_alignments",
            "reference_segments": [asdict(segment) for segment in reference.forced_timeline],
            "speaker_count_segments": [asdict(segment) for segment in reference.speaker_count_timeline],
            "reference_words": [
                {
                    "speaker": word["speaker"],
                    "start_s": word["start_time"],
                    "end_s": word["end_time"],
                    "text": word["words"],
                }
                for word in words
            ],
        }
        grouped[clip.language].append((row, reference_record(clip, reference), reference, words))
        print(json.dumps({"prepared": clip.clip_id, "language": clip.language}), flush=True)
    statistics = []
    for language, items in sorted(grouped.items()):
        rows = [item[0] for item in items]
        write_jsonl(destination / "manifests" / f"public-{language}.jsonl", rows)
        write_jsonl(
            destination / "manifests-local" / f"public-{language}.jsonl",
            [{**row, "audio_path": str((audio_root / (row["id"] + ".wav")).resolve())} for row in rows],
        )
        reference_root = destination / "references" / language
        write_jsonl(reference_root / "official.jsonl", [item[1] for item in items])
        write_jsonl(
            reference_root / "self-hypothesis.jsonl",
            [
                {
                    "id": row["id"],
                    "status": "ok",
                    "text_by_speaker": row["text_by_speaker"],
                    "text_segments": row["transcript_segments"],
                }
                for _, row, _, _ in items
            ],
        )
        (reference_root / "reference.rttm").write_text(
            "".join(line for row, _, reference, _ in items for line in rttm_rows(row["id"], reference.forced_timeline)),
            encoding="utf-8",
        )
        (reference_root / "reference.uem").write_text(
            "".join("{} 1 0 {:.9f}\n".format(row["id"], row["evaluation_duration_s"]) for row in rows), encoding="utf-8"
        )
        words = [word for item in items for word in item[3]]
        (reference_root / "speaker_words.seglst.json").write_text(
            json.dumps(words, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        (reference_root / "reference.seglst.json").write_text(
            json.dumps(words, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        write_jsonl(
            reference_root / "manifest.jsonl",
            [{"id": row["id"], "duration": row["evaluation_duration_s"]} for row in rows],
        )
        write_jsonl(reference_root / "speaker_words.jsonl", [{"id": item[0]["id"], "words": item[3]} for item in items])
        statistics.append(
            {
                "language": language,
                "recordings": len(rows),
                "total_duration_s": sum(row["duration_s"] for row in rows),
                "max_duration_s": max(row["duration_s"] for row in rows),
                "speaker_count_distribution": json.dumps(
                    dict(sorted(Counter(row["n_speakers"] for row in rows).items()))
                ),
                "overlap_distribution": json.dumps(dict(sorted(Counter(row["overlap_type"] for row in rows).items()))),
                "version_distribution": json.dumps(dict(sorted(Counter(row["version"] for row in rows).items()))),
            }
        )
    with (destination / "statistics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(statistics[0]))
        writer.writeheader()
        writer.writerows(statistics)
    (destination / "audio.sha256").write_text("".join(audio_hashes), encoding="utf-8")
    receipt = {
        "toolkit_provenance": provenance,
        "dataset_revision": selection.resolved_revision,
        "source_selection_sha256": selection.selection_sha256,
        "source_audio_verification": {"files_checked": files_checked, "total_bytes": total_bytes},
        "mono_mix_manifest": mono_mix_manifest(),
        "recordings": len(selection.clips),
        "languages": LANGUAGES,
        "audio_manifest_sha256": hashlib.sha256("".join(audio_hashes).encode()).hexdigest(),
        "blob_prefix": blob_prefix,
        "audio_policy": "official build_mono_mix; mono-mix-v1",
        "reference_policy": "official reference_from_clip; forced words merged at gaps <= 0.20 s",
    }
    (destination / "prepare-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


def main():
    """Prepare an already downloaded, revision-pinned public selection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--blob-prefix", required=True)
    args = parser.parse_args()
    prepare(args.source, args.output, args.blob_prefix)


if __name__ == "__main__":
    main()
