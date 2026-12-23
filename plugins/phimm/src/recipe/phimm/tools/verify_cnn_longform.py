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
"""Dry-run the unchanged CNN multi-segment validation loader without model inference."""

import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from recipe.phimm.tools.prepare_cnn_longform import RATE, encoded, validation_source


def dry_run(directory, count=20, version="v1"):
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    from recipe.phimm.agentic.context_prompt import ContextPrompt
    from recipe.phimm.agentic.dataset import ASRDataset
    from recipe.phimm.agentic.details import expand_segments
    from recipe.phimm.agentic.scoring import score_response
    from recipe.phimm.utils.audio import load_audio, load_raw_audio

    torch.set_num_threads(1)
    root = Path(directory)
    config_directory = Path(__file__).resolve().parents[1] / "config/v2611_dev/eval"
    OmegaConf.register_new_resolver("eval", lambda text: eval(text, {"__builtins__": {}}, {}), replace=True)
    report = {
        "started_pst": datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(),
        "model_inference": False,
        "loader": "ASRDataset -> expand_segments -> load_raw_audio -> load_audio",
        "context": "opt_base, context disabled"
        if version == "v1a"
        else "OpenLong reference context, preceding-reference max_history=1",
        "concurrency": 1,
        "datasets": {},
    }
    for kind in ("session", "chunk60_90"):
        with initialize_config_dir(config_dir=str(config_directory), version_base=None):
            config = compose(config_name=f"eval_cnn_{kind}_{'v1a' if version == 'v1a' else 'reference_context'}")
        if version == "v1a":
            from recipe.phimm.tools.prepare_cnn_longform_v1a import validation_source as v1a_source

            if config.asr.context_aware.enable or config.asr.context_aware.validation_source is not None:
                raise ValueError("CNN v1a must inherit disabled context from opt_base")
        elif not config.asr.context_aware.enable or config.asr.context_aware.validation_source != "reference":
            raise ValueError("CNN eval must retain the existing OpenLong reference-context settings")
        source = OmegaConf.to_container(config.data.val_data[0][0], resolve=True)
        expected_source = (
            v1a_source(kind, source["jsonl_paths"])[0]
            if version == "v1a"
            else validation_source(kind, source["jsonl_paths"])
        )
        if source != expected_source:
            raise ValueError("Committed validation YAML disagrees with the manifest schema")
        source["jsonl_paths"] = str(root / kind / "en.jsonl")
        data_config = OmegaConf.create(OmegaConf.to_container(config.data, resolve=True))
        data_config.val_data = [[source]]
        dataset = ASRDataset("val", None, data_config)
        if len(dataset) != count:
            raise ValueError(f"Expected exactly {count} independent {kind} samples, got {len(dataset)}")
        results = []
        for index in range(count):
            started = time.monotonic()
            item = dataset[index]
            info = item["extra_info"]
            segments = expand_segments(item)
            if len(segments) != info["n_segments"] or len(info["audio_length"]) != len(segments):
                raise ValueError("Dataset segment count disagrees with per-sentence metadata")
            if item["reward_model"]["ground_truth"] != " ".join(info["segment_reference_texts"]):
                raise ValueError("The complete parent reference changed during validation loading")
            context = ContextPrompt("text", max_history=config.asr.context_aware.max_history)
            raw_frames = loaded_frames = padding_segments = 0
            for segment_index, segment in enumerate(segments):
                if segment["asr_reference_text"] != info["segment_reference_texts"][segment_index]:
                    raise ValueError("Sentence references changed order")
                if segment_index == 0 and context.prompt:
                    raise ValueError("Reference context leaked across sample boundaries")
                context.observe(segment["asr_reference_text"])
                audio, rate = load_raw_audio(segment)
                expected_frames = round(info["audio_length"][segment_index] * RATE)
                if rate != RATE or len(audio) != expected_frames:
                    raise ValueError(f"Actual sentence audio length disagrees with utt_index: {info['id']}")
                decoded, decoded_rate = load_audio({"audio": audio, "sr": rate}, max_dur=config.data.max_audio_dur)
                if decoded_rate != RATE or len(decoded) != max(round(0.16 * RATE), expected_frames):
                    raise ValueError("Existing decoder preprocessing changed the expected sample count")
                raw_frames += expected_frames
                loaded_frames += len(decoded)
                padding_segments += len(decoded) != expected_frames
                if segment_index and segment_index % 100 == 0:
                    print(encoded({"kind": kind, "sample": index, "segments_loaded": segment_index}), flush=True)
            if raw_frames != round(info["total_audio_length"] * RATE):
                raise ValueError("Summed sentence durations disagree with the parent duration")
            result = score_response(config, item, info["segment_reference_texts"])
            if result["n_err"] != 0:
                raise ValueError("Perfect ordered sentence responses must score zero whole-sample WER")
            results.append(
                {
                    "id": info["id"],
                    "n_segments": len(segments),
                    "raw_audio_seconds": raw_frames / RATE,
                    "decoder_audio_seconds": loaded_frames / RATE,
                    "decoder_edge_padded_segments": padding_segments,
                    "perfect_reference_wer": result["wer"],
                    "elapsed_seconds": time.monotonic() - started,
                }
            )
            print(encoded({"kind": kind, "sample_complete": index + 1, **results[-1]}), flush=True)
        report["datasets"][kind] = {
            "effective_context_aware": OmegaConf.to_container(config.asr.context_aware, resolve=True),
            "effective_opt": {
                "val_batch_size": config.data.val_batch_size,
                "max_num_seqs": config.actor_rollout_ref.rollout.max_num_seqs,
                "max_num_batched_tokens": config.actor_rollout_ref.rollout.max_num_batched_tokens,
            },
            "samples": len(results),
            "manifest_sha256": hashlib.sha256((root / kind / "en.jsonl").read_bytes()).hexdigest(),
            "segments": sum(row["n_segments"] for row in results),
            "raw_audio_seconds": sum(row["raw_audio_seconds"] for row in results),
            "decoder_audio_seconds": sum(row["decoder_audio_seconds"] for row in results),
            "results": results,
        }
        (root / "dry_run.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    report["finished_pst"] = datetime.now(ZoneInfo("America/Los_Angeles")).isoformat()
    report["passed"] = True
    (root / "dry_run.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(encoded({"dry_run_passed": True, "report": str(root / "dry_run.json")}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--version", choices=("v1", "v1a"), default="v1")
    args = parser.parse_args()
    dry_run(args.directory, args.count, args.version)


if __name__ == "__main__":
    main()
