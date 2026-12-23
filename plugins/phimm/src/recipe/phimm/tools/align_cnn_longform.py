# Copyright 2026 Bo Ren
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
"""Align whole CNN source utterances on one reserved GPU per deterministic shard."""

import argparse
import hashlib
import importlib.metadata
import json
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from recipe.phimm.tools.align_mix4_reference import duration_bounded_align
from recipe.phimm.tools.prepare_cnn_longform_v1a import (
    RATE,
    assign_words,
    encoded,
    read_rows,
    source_digest,
    split_frames,
)

TIMESTAMP_POLICY = "duration_bounded_logit_argmax"


def align_words(aligner, audio, rate, text):
    return duration_bounded_align(aligner, [(audio, rate)], [text], ["English"])[0]


def alignment_units(processor, text):
    groups = [
        processor.split_segment_with_chinese(cleaned) if (cleaned := processor.clean_token(word)) else []
        for word in text.split()
    ]
    return [len(group) for group in groups], [unit for group in groups for unit in group]


def align(args):
    import torch
    from qwen_asr import Qwen3ForcedAligner

    from recipe.phimm.utils.audio import load_raw_audio

    if not 0 <= args.rank < args.world_size:
        raise ValueError("Invalid shard rank")
    root = Path(args.output_dir)
    root.mkdir(exist_ok=True, parents=True)
    model_path = Path(args.model)
    if not model_path.is_dir():
        raise ValueError("Use a downloaded, revision-pinned model snapshot directory")
    source_sha = hashlib.sha256(Path(args.candidates).read_bytes()).hexdigest()
    settings = dict(
        input_sha256=source_sha,
        model=str(model_path.resolve()),
        rank=args.rank,
        world_size=args.world_size,
        timestamp_policy=TIMESTAMP_POLICY,
    )
    meta = root / f"part-{args.rank:03d}.metadata.json"
    output = root / f"part-{args.rank:03d}.jsonl"
    if meta.exists() and any(json.loads(meta.read_text()).get(key) != value for key, value in settings.items()):
        raise ValueError("Alignment resume settings differ")
    if output.exists() and not meta.exists():
        raise ValueError("Existing alignment has no provenance metadata")
    previous = {row["utt_id"]: row for row in read_rows(output)} if output.exists() else {}
    metadata = dict(
        settings,
        started_pst=datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(),
        packages={name: importlib.metadata.version(name) for name in ("qwen-asr", "torch", "transformers")},
        completed=False,
    )
    meta.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    started = time.monotonic()
    aligner = Qwen3ForcedAligner.from_pretrained(str(model_path), dtype=torch.bfloat16, device_map="cuda:0")
    count = errors = 0
    with output.open("a") as stream:
        for index, utterance in enumerate(read_rows(args.candidates)):
            if index % args.world_size != args.rank:
                continue
            count += 1
            digest = source_digest(utterance)
            if utterance["utt_id"] in previous:
                if previous[utterance["utt_id"]]["source_sha256"] != digest:
                    raise ValueError("Alignment resume source differs")
                errors += bool(previous[utterance["utt_id"]].get("error"))
                continue
            row = dict(utt_id=utterance["utt_id"], source_sha256=digest)
            try:
                audio, rate = load_raw_audio({"audio_path": utterance["audio_path"]})
                if rate != RATE or len(audio) != round(utterance["audio_length"] * RATE):
                    raise ValueError("alignment_source_duration_mismatch")
                unit_counts, expected_units = alignment_units(aligner.aligner_processor, utterance["text"])
                aligned = align_words(aligner, audio, rate, utterance["text"])
                if [word.text for word in aligned] != expected_units:
                    raise ValueError("alignment_token_mapping_mismatch")
                spans = [dict(text=word.text, start=word.start_time, end=word.end_time) for word in aligned]
                row.update(words=spans, unit_counts=unit_counts, bounds_diagnostics=aligner.last_bounds_diagnostics[0])
                texts = assign_words(
                    utterance["text"],
                    spans,
                    unit_counts,
                    split_frames(utterance["audio_length"]),
                    allow_empty=utterance["audio_length"] > 90,
                )
                row.update(
                    words=spans,
                    unit_counts=unit_counts,
                    segment_reference_texts=texts,
                    zero_duration_units=sum(word["start"] == word["end"] for word in spans),
                )
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as error:
                row["error"] = (
                    str(error)
                    if isinstance(error, ValueError) and str(error).startswith("alignment_")
                    else f"alignment_failed_{type(error).__name__}"
                )
                errors += 1
            stream.write(encoded(row) + "\n")
            stream.flush()
            print(encoded(dict(rank=args.rank, completed=count, failed=errors)), flush=True)
    metadata.update(
        completed=True,
        utterances=count,
        errors=errors,
        elapsed_seconds=time.monotonic() - started,
        finished_pst=datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(),
    )
    meta.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    align(parser.parse_args())


if __name__ == "__main__":
    main()
