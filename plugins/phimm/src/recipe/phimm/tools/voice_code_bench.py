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
import subprocess
import sys
from pathlib import Path

REVISION = "8edfa398aa5575816d940793e4e2b8c6430184da"
OUTPUT_ROOT = "az://orngwus2cresco/data/boren/data/Evaluation/voice_code_bench_20261215_v1"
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


def prepare(args):
    """Call the external MoE chunker unchanged and retain complete parent text."""
    import blobfile as bf
    import numpy as np

    from recipe.phimm.utils.open_asr_normalizer.upstream.normalizer import EnglishTextNormalizer

    sys.path.insert(0, str(args.moe_chunk_dir.parent))
    module = importlib.import_module(args.moe_chunk_dir.name + ".svad")
    chunker = module.SVadChunker(max_len_sec=30)
    source = args.source_dir
    metadata = [json.loads(line) for line in (source / "data/metadata.jsonl").read_text().splitlines()]
    if len(metadata) != 300 or len({row["audio_id"] for row in metadata}) != 300:
        raise ValueError("Expected exactly 300 unique recordings")
    rows = []
    for row in metadata:
        relative = Path(row["file_name"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe dataset audio path")
        audio_file = source / "data" / relative
        waveform = (
            np.frombuffer(
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-threads",
                        "1",
                        "-i",
                        str(audio_file),
                        "-f",
                        "s16le",
                        "-ac",
                        "1",
                        "-acodec",
                        "pcm_s16le",
                        "-ar",
                        "16000",
                        "-",
                    ],
                    check=True,
                    capture_output=True,
                ).stdout,
                np.int16,
            ).astype(np.float32)
            / 32768.0
        )
        bounds = chunker.chunk(waveform, 16000)
        if not bounds or any(
            not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= len(waveform) / 16000)
            or end - start > 30.001
            for start, end in bounds
        ):
            raise ValueError(f"Invalid MoE SVAD bounds: {row['audio_id']}: {bounds}")
        audio_uri = args.output_root + "/source/data/" + relative.as_posix()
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
        rows.append(
            {
                "id": row["audio_id"],
                "text": row["transcripts"]["canonical"],
                "keywords": [entity["canonical"] for entity in entities],
                "language": "English",
                "audio_path": [f"{audio_uri}#{start}:{end}" for start, end in bounds],
                "duration": len(waveform) / 16000,
                "n_segments": len(bounds),
                "parent_audio_path": audio_uri,
                "extra_info": info,
                **info,
            }
        )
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
        "segmentation": {
            "method": "MoE.SVadChunker",
            "max_len_sec": 30,
            "moe_reference": "dc86f4a54",
            "module_sha256": hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
            "model_sha256": hashlib.sha256(
                (args.moe_chunk_dir / "resource/svad_seq_quant.onnx").read_bytes()
            ).hexdigest(),
            "model_source": "verl plugins/phimm/src/recipe/phimm/utils/svad/resource/svad_seq_quant.onnx",
            "boundary_adjustment": False,
            "waveform_loader": "whisper.load_audio-equivalent ffmpeg PCM16",
        },
        "reference_scope": "parent",
        "segment_references_required": False,
        "entity_boundary_crossings": None,
        "entity_boundary_crossings_unknown": sum(len(row["entities"]) for row in rows),
        "entity_boundary_crossings_reason": "原数据没有实体时间戳；按主人最新要求不强制对齐，不将未知当作零。",
        "normalization_examples": {value: normalize(value) for value in ("212-555-0100", "--dry-run", "SKU-OLV-4832")},
        "superseded_manifests": [],
    }
    from recipe.phimm.data.u2_full_reference import publish_identical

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
    print(json.dumps(audit, ensure_ascii=False), flush=True)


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
    """Rescore every complete recording and pool counts by entity category/bucket."""
    from recipe.phimm.data.u2_full_reference import read_rows
    from recipe.phimm.reward.asr_eval import _english_eval_normalizer, measure_openasr_en_wer, openasr_en_eval
    from recipe.phimm.reward.asr_measure import _keyword_indices, compute_kw_score
    from recipe.phimm.reward.asr_response import get_hyp_text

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
        main = openasr_en_eval(result["output"], row["text"], version=2609, extra_info=row)
        acoustic = measure_openasr_en_wer(hypothesis, row["acoustic"])
        groups["all"].update(
            {
                "n_err": main["n_err"],
                "n_ref": main["n_ref"],
                "recordings": 1,
                "acoustic_n_err": acoustic["n_err"],
                "acoustic_n_ref": acoustic["n_ref"],
            }
        )
        entities = collections.defaultdict(list)
        for entity in row["entities"]:
            for group in ["all", "type/" + entity["type"], *["bucket/" + bucket for bucket in entity["buckets"]]]:
                entities[group].append(entity["canonical"])
        normalized = (_english_eval_normalizer(row["text"]), _english_eval_normalizer(hypothesis))
        for group, keywords in entities.items():
            normalized_keywords = [_english_eval_normalizer(keyword) for keyword in keywords]
            counts = compute_kw_score(
                row["text"],
                hypothesis,
                keywords=normalized_keywords,
                text_norm="identity",
                normalized_pair=normalized,
                include_char=False,
            )
            display = display_keyword_counts(row["text"], hypothesis, keywords)
            groups[group].update(
                {
                    "kw_nerr": counts["kw_nerr"],
                    "kw_nref": counts["kw_nref"],
                    "display_kw_nerr": display["kw_nerr"],
                    "display_kw_nref": display["kw_nref"],
                    "entities": len(keywords),
                    "normalized_matched_entities": sum(
                        bool(_keyword_indices(normalized[0].split(), [keyword.split()]))
                        for keyword in normalized_keywords
                    ),
                }
            )
            if group != "all":
                groups[group].update(
                    {
                        "n_err": main["n_err"],
                        "n_ref": main["n_ref"],
                        "recordings": 1,
                        "acoustic_n_err": acoustic["n_err"],
                        "acoustic_n_ref": acoustic["n_ref"],
                    }
                )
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
        for prefix in ("", "acoustic_", "kw_", "display_kw_"):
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
