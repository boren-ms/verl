# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""Prepare parent-level VoiceCodeBench manifests and audit saved generations."""

import argparse
import collections
import hashlib
import importlib
import json
import math
import re
import sys
from pathlib import Path

REVISION = "8edfa398aa5575816d940793e4e2b8c6430184da"
# v2 matches MoE run_voice_code_bench: 16 kHz soxr audio, SVAD on it, acoustic reference.
# v1 (48 kHz WAV, canonical reference) stays readable by ``score`` for old results.
OUTPUT_ROOT = "az://orngwus2cresco/data/boren/data/Evaluation/voice_code_bench_20261215_v2"
SAMPLE_RATE = 16000
ALNUM_EXCLUDED = frozenset(
    {"url", "email_address", "file_path", "command", "postal_address", "date", "time", "measurement"}
)


def entity_buckets(entity):
    """Classify canonical values, never hypotheses or normalized spellings."""
    value = entity["canonical"]
    compact = "".join(character for character in value if character.isalnum())
    digit = bool(re.search(r"[0-9]", value))
    alnum = (
        entity["type"] not in ALNUM_EXCLUDED and len(compact) >= 7 and bool(re.search(r"[A-Za-z]", compact)) and digit
    )
    return [name for name, present in (("contains_digits", digit), ("alnum", alnum)) if present]


def acoustic_reference_row(row):
    """Score against the acoustic transcript, as MoE ``run_voice_code_bench`` does.

    MoE's VoiceCodeBench loader sets ``text`` to ``transcripts["acoustic"]`` and its
    ``hfwer_en`` scorer normalizes that once. Keywords therefore use each entity's
    acoustic spelling, which occurs verbatim in the acoustic transcript. The canonical
    transcript is kept for canonical WER and display keyword diagnostics.
    Idempotent, so it also converts v1 canonical rows.
    """
    canonical = row.get("canonical", row["text"])
    info = {**row["extra_info"], "canonical": canonical, "reference": "acoustic"}
    return {
        **row,
        "text": row["acoustic"],
        "keywords": [entity["acoustic"] for entity in row["entities"]],
        "canonical": canonical,
        "reference": "acoustic",
        "extra_info": info,
    }


def resample_16k_pcm16(audio_file):
    """Return ``(int16 samples, WAV bytes)`` as upstream ``Audio(sampling_rate=16000)`` decodes.

    The Open ASR snapshot MoE evaluates down-mixes to mono and resamples with soxr VHQ,
    then stores 16-bit WAV. Matching it sample for sample matters: SVAD boundaries and
    decoding both change when another resampler is used.
    """
    import io

    import numpy as np
    import soundfile as sf
    import soxr

    data, rate = sf.read(audio_file, dtype="float32", always_2d=True)
    resampled = soxr.resample(data.mean(axis=1), rate, SAMPLE_RATE, quality="VHQ")
    buffer = io.BytesIO()
    sf.write(buffer, resampled, SAMPLE_RATE, subtype="PCM_16", format="WAV")
    samples, _ = sf.read(io.BytesIO(buffer.getvalue()), dtype="int16")
    return np.asarray(samples), buffer.getvalue()


def prepare(args):
    """Resample like MoE's snapshot, call the external MoE chunker unchanged, keep parent text."""
    import blobfile as bf

    from recipe.phimm.data.u2_full_reference import publish_identical
    from recipe.phimm.utils.open_asr_normalizer.upstream.normalizer import EnglishTextNormalizer

    sys.path.insert(0, str(args.moe_chunk_dir.parent))
    module = importlib.import_module(args.moe_chunk_dir.name + ".svad")
    chunker = module.SVadChunker(max_len_sec=30)
    source = args.source_dir
    metadata = [json.loads(line) for line in (source / "data/metadata.jsonl").read_text().splitlines()]
    if len(metadata) != 300 or len({row["audio_id"] for row in metadata}) != 300:
        raise ValueError("Expected exactly 300 unique recordings")
    rows, audio_hashes = [], {}
    for row in metadata:
        relative = Path(row["file_name"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe dataset audio path")
        samples, payload = resample_16k_pcm16(source / "data" / relative)
        audio_uri = args.output_root + "/audio16k/" + relative.as_posix()
        publish_identical(audio_uri, payload)
        audio_hashes[relative.as_posix()] = hashlib.sha256(samples.tobytes()).hexdigest()
        # whisper.load_audio passes 16 kHz mono PCM16 through ffmpeg unchanged.
        waveform = samples.astype("float32") / 32768.0
        bounds = chunker.chunk(waveform, SAMPLE_RATE)
        if not bounds or any(
            not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= len(waveform) / SAMPLE_RATE)
            or end - start > 30.001
            for start, end in bounds
        ):
            raise ValueError(f"Invalid MoE SVAD bounds: {row['audio_id']}: {bounds}")
        bounds = [[float(start), float(end)] for start, end in bounds]
        entities = [{**entity, "buckets": entity_buckets(entity)} for entity in row["entities"]]
        info = {
            "audio_id": row["audio_id"],
            "entities": entities,
            "entity_types": row["entity_types"],
            "acoustic": row["transcripts"]["acoustic"],
            "source_revision": REVISION,
            "svad_bounds": bounds,
            "reference_scope": "parent",
        }
        canonical = {
            "id": row["audio_id"],
            "text": row["transcripts"]["canonical"],
            "keywords": [entity["canonical"] for entity in entities],
            "language": "English",
            "audio_path": [f"{audio_uri}#{start}:{end}" for start, end in bounds],
            "duration": len(waveform) / SAMPLE_RATE,
            "n_segments": len(bounds),
            "parent_audio_path": audio_uri,
            "extra_info": info,
            **info,
        }
        rows.append(acoustic_reference_row(canonical))
        print(json.dumps({"prepared": len(rows), "segments": len(bounds)}), flush=True)
    normalize = EnglishTextNormalizer()
    audit = {
        "source": "besimple-ai/voice-code-bench",
        "revision": REVISION,
        "source_files": json.loads(args.source_hashes.read_text()),
        "samples": len(rows),
        "segments": sum(row["n_segments"] for row in rows),
        "entities": sum(len(row["entities"]) for row in rows),
        "audio_seconds": sum(row["duration"] for row in rows),
        "entity_types": dict(collections.Counter(entity["type"] for row in rows for entity in row["entities"])),
        "buckets": dict(
            collections.Counter(bucket for row in rows for entity in row["entities"] for bucket in entity["buckets"])
        ),
        "audio": {
            "root": args.output_root + "/audio16k",
            "processing": "soundfile float32, channel mean, soxr VHQ to 16 kHz, PCM_16 WAV",
            "matches": "Open ASR VoiceCodeBench snapshot used by MoE run_voice_code_bench",
            "pcm16_sha256": audio_hashes,
        },
        "segmentation": {
            "method": "MoE.SVadChunker",
            "max_len_sec": 30,
            "moe_reference": "25270fcc3",
            "module_sha256": hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
            "model_sha256": hashlib.sha256(
                (args.moe_chunk_dir / "resource/svad_seq_quant.onnx").read_bytes()
            ).hexdigest(),
            "model_source": "verl plugins/phimm/src/recipe/phimm/utils/svad/resource/svad_seq_quant.onnx",
            "boundary_adjustment": False,
            "waveform_loader": "16 kHz PCM16 above, as whisper.load_audio returns it",
        },
        "reference": "acoustic",
        "reference_scope": "parent",
        "segment_references_required": False,
        "entity_boundary_crossings": None,
        "entity_boundary_crossings_unknown": sum(len(row["entities"]) for row in rows),
        "entity_boundary_crossings_reason": "原数据没有实体时间戳；不强制对齐，不将未知当作零。",
        "normalization_examples": {value: normalize(value) for value in ("212-555-0100", "--dry-run", "SKU-OLV-4832")},
        "superseded_manifests": [OUTPUT_ROOT.replace("_v2", "_v1") + "/data.jsonl"],
    }
    for name, payload in (
        ("data.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)),
        ("smoke.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows[:3])),
        ("preparation.json", json.dumps(audit, ensure_ascii=False, indent=2) + "\n"),
    ):
        publish_identical(args.output_root + "/" + name, payload.encode())
    for record in audit["source_files"]:
        with bf.BlobFile(args.output_root + "/source/" + record["path"], "rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != record["sha256"]:
            raise ValueError("Uploaded source hash mismatch: " + record["path"])
    print(json.dumps({key: value for key, value in audit.items() if key != "audio"}, ensure_ascii=False), flush=True)


def display_keyword_counts(reference, hypothesis, keywords):
    """Count case/punctuation-sensitive keyword words, including edge punctuation."""
    from jiwer import process_words

    from recipe.phimm.reward.asr_measure import _keyword_error_counts

    def indices(text):
        spans = [match.span() for match in re.finditer(r"\S+", text)]
        selected = set()
        for keyword in keywords:
            for match in re.finditer(r"(?<!\w)" + re.escape(keyword) + r"(?!\w)", text):
                selected.update(
                    index for index, (start, end) in enumerate(spans) if start < match.end() and end > match.start()
                )
        return selected

    alignment = process_words(reference, hypothesis).alignments[0]
    errors, references = _keyword_error_counts(alignment, indices(reference), indices(hypothesis))
    return {"kw_nerr": errors, "kw_nref": references}


def score(args):
    """Rescore every complete recording and pool counts by entity category/bucket.

    ``n_err``/``n_ref`` and ``kw_*`` follow the manifest reference (acoustic for v2,
    matching MoE; canonical for v1). ``acoustic_*`` and ``canonical_*`` WER,
    canonical normalized keywords and display keywords are reported for both manifests.
    ``canonical_basic_*`` adds BasicTextNormalizer WER and keyword WER without
    changing the existing metrics. Keyword matching retains ``compute_kw_score`` semantics.
    """
    from recipe.phimm.data.u2_full_reference import read_rows
    from recipe.phimm.reward.asr_eval import (
        _english_eval_normalizer,
        measure_basic_wer,
        measure_openasr_en_wer,
        openasr_en_eval,
    )
    from recipe.phimm.reward.asr_measure import _keyword_indices, compute_kw_score
    from recipe.phimm.reward.asr_response import get_hyp_text

    def keyword_counts(reference, hypothesis, keywords):
        normalized = (_english_eval_normalizer(reference), _english_eval_normalizer(hypothesis))
        normalized_keywords = [_english_eval_normalizer(keyword) for keyword in keywords]
        counts = compute_kw_score(
            reference,
            hypothesis,
            keywords=normalized_keywords,
            text_norm="identity",
            normalized_pair=normalized,
            include_char=False,
        )
        matched = sum(
            bool(_keyword_indices(normalized[0].split(), [keyword.split()])) for keyword in normalized_keywords
        )
        return counts["kw_nerr"], counts["kw_nref"], matched

    expected = {row["id"]: row for row in read_rows(args.manifest)}
    results = read_rows(args.results)
    groups = collections.defaultdict(collections.Counter)
    seen, predictions = set(), []
    for result in results:
        detail = result["asr_detail"]
        detail = json.loads(detail) if isinstance(detail, str) else detail
        identifier = detail["extra_info"]["id"]
        if identifier in seen or identifier not in expected:
            raise ValueError("Duplicate or unknown generation: " + identifier)
        seen.add(identifier)
        row = expected[identifier]
        hypothesis = get_hyp_text(result["output"], version=2609)
        if result["gts"] != row["text"] or len(detail["segment_outputs"]) != row["n_segments"]:
            raise ValueError("Incomplete segments or changed reference: " + identifier)
        canonical_text = row.get("canonical", row["text"])
        main = openasr_en_eval(result["output"], row["text"], version=2609, extra_info=row)
        acoustic = measure_openasr_en_wer(hypothesis, row["acoustic"])
        canonical = measure_openasr_en_wer(hypothesis, canonical_text)
        canonical_basic = measure_basic_wer(hypothesis, canonical_text)
        wer_counts = {
            "n_err": main["n_err"],
            "n_ref": main["n_ref"],
            "recordings": 1,
            "acoustic_n_err": acoustic["n_err"],
            "acoustic_n_ref": acoustic["n_ref"],
            "canonical_n_err": canonical["n_err"],
            "canonical_n_ref": canonical["n_ref"],
            "canonical_basic_n_err": canonical_basic["n_err"],
            "canonical_basic_n_ref": canonical_basic["n_ref"],
        }
        groups["all"].update(wer_counts)
        entities = collections.defaultdict(list)
        for entity, keyword in zip(row["entities"], row["keywords"], strict=True):
            for group in ["all", "type/" + entity["type"], *["bucket/" + bucket for bucket in entity["buckets"]]]:
                entities[group].append((keyword, entity["canonical"]))
        for group, pairs in entities.items():
            keywords, canonical_keywords = [pair[0] for pair in pairs], [pair[1] for pair in pairs]
            kw_err, kw_ref, matched = keyword_counts(row["text"], hypothesis, keywords)
            canonical_err, canonical_ref, _ = keyword_counts(canonical_text, hypothesis, canonical_keywords)
            basic_keywords = compute_kw_score(
                canonical_text,
                hypothesis,
                keywords=canonical_keywords,
                text_norm="basic",
                include_char=False,
            )
            display = display_keyword_counts(canonical_text, hypothesis, canonical_keywords)
            groups[group].update(
                {
                    "kw_nerr": kw_err,
                    "kw_nref": kw_ref,
                    "canonical_kw_nerr": canonical_err,
                    "canonical_kw_nref": canonical_ref,
                    "canonical_basic_kw_nerr": basic_keywords["kw_nerr"],
                    "canonical_basic_kw_nref": basic_keywords["kw_nref"],
                    "display_kw_nerr": display["kw_nerr"],
                    "display_kw_nref": display["kw_nref"],
                    "entities": len(pairs),
                    "normalized_matched_entities": matched,
                }
            )
            if group != "all":
                groups[group].update(wer_counts)
        predictions.append(
            {
                "audio_id": identifier,
                "voice_code_bench_revision": REVISION,
                "pred_text": hypothesis,
                "text": row["acoustic"],
            }
        )
    if seen != set(expected):
        raise ValueError(f"Missing {len(set(expected) - seen)} recordings")
    output = {}
    for name, counts in sorted(groups.items()):
        output[name] = dict(counts)
        for prefix in (
            "",
            "acoustic_",
            "canonical_",
            "kw_",
            "canonical_kw_",
            "display_kw_",
            "canonical_basic_",
            "canonical_basic_kw_",
        ):
            err, ref = (prefix + "nerr", prefix + "nref") if "kw_" in prefix else (prefix + "n_err", prefix + "n_ref")
            if ref in counts:
                output[name][prefix + "wer"] = counts[err] / counts[ref] if counts[ref] else None
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    args.output.with_suffix(".vcb_manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in predictions))
    print(json.dumps(output, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    preparation = subparsers.add_parser("prepare")
    preparation.add_argument("--source-dir", type=Path, required=True)
    preparation.add_argument("--source-hashes", type=Path, required=True)
    preparation.add_argument("--moe-chunk-dir", type=Path, required=True)
    preparation.add_argument("--output-root", default=OUTPUT_ROOT)
    scoring = subparsers.add_parser("score")
    scoring.add_argument("--manifest", default=OUTPUT_ROOT + "/data.jsonl")
    scoring.add_argument("--results", required=True)
    scoring.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (prepare if args.command == "prepare" else score)(args)


if __name__ == "__main__":
    main()
