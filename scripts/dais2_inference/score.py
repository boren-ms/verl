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

"""Adapt complete saved generations and run CPU-only official/protocol/P1 scoring."""

import argparse
import importlib
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from scripts.dais2_inference.prepare import LANGUAGES, RUNTIME_COMMIT, SCORING_COMMIT, load_manifests, write_jsonl


def read_records(files):
    """Reject duplicate IDs and missing outputs rather than silently dropping failures."""
    records = {}
    for source in files:
        for line in source.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            identifier = row["id"]
            if identifier in records:
                raise ValueError("duplicate generation or manifest ID")
            records[identifier] = row
    if not records:
        raise ValueError("empty generation or manifest input")
    return records


def verify_checkout(root, expected_commit):
    """Require a clean checkout at the exact pinned dependency commit."""
    actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if actual != expected_commit:
        raise ValueError("dependency checkout commit mismatch")
    dirty = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip()
    if dirty:
        raise ValueError("dependency checkout has tracked modifications")
    return actual


def adapt(manifests, details, destination, meeting_eval, single_language=False):
    """Preserve every request and existing parser semantics in both scoring inputs."""
    if manifests.keys() != details.keys():
        raise ValueError("generation IDs must exactly cover the manifest; declare failures explicitly")
    grouped = defaultdict(list)
    for identifier, manifest in sorted(manifests.items()):
        row = details[identifier]
        status = row.get("status", "ok")
        if status not in {"ok", "failed"}:
            raise ValueError("unknown generation status")
        parsed, failure = ([], "explicit failed request") if status == "failed" else meeting_eval.parse_row(row)
        recovered = failure == "dropped incomplete trailing object" or bool(failure and failure.startswith("lenient:"))
        failed = status == "failed" or bool(failure and not recovered)
        normalized = {
            **row,
            "id": identifier,
            "audio_path": manifest["audio_path"],
            "status": "failed" if failed else "ok",
        }
        sidecar = {"id": identifier, "status": normalized["status"]}
        if failed:
            normalized["raw_response"] = "[]"
            normalized["truncated"] = False
            normalized["failure_reason"] = failure
            sidecar["failure_reason"] = failure
        else:
            sidecar["text_segments"] = [
                {
                    "speaker": str(segment["speaker"]) if segment["speaker"] is not None else "<unassigned>",
                    "text": segment["text"],
                }
                for segment in parsed
            ]
        grouped[manifest["language"]].append((normalized, sidecar))
    if single_language and len(grouped) != 1:
        raise ValueError("single-language adaptation requires exactly one language")
    for language, pairs in sorted(grouped.items()):
        root = destination if single_language else destination / language
        write_jsonl(root / "details.jsonl", [row for row, _ in pairs])
        write_jsonl(root / "hypothesis.jsonl", [row for _, row in pairs])
        (root / "hypothesis.rttm").write_text(
            "".join(meeting_eval.hypothesis_rttm_lines([row for row, _ in pairs])), encoding="utf-8"
        )
    return {
        language: {"recordings": len(pairs), "failed": sum(row["status"] == "failed" for row, _ in pairs)}
        for language, pairs in grouped.items()
    }


def scoring_commands(prepared, destination, runtime_root, qwen_eval, languages):
    """Generate CPU commands in dependency order, preserving raw and P1 separation."""
    commands = []
    for language in languages:
        root = destination / language
        reference = prepared / "references" / language
        for variant in ("raw", "P1"):
            detail_file = root / "details.jsonl" if variant == "raw" else root / "details.P1.jsonl"
            target = root / variant
            if variant == "P1":
                commands.append(
                    {
                        "stage": "P1",
                        "language": language,
                        "argv": [
                            sys.executable,
                            str(runtime_root / "scripts/diar_grpo/e0_postproc/postproc.py"),
                            "--variant",
                            "P1",
                            "--details",
                            str(root / "details.jsonl"),
                            "--audio-dir",
                            str(prepared / "audio"),
                            "--lang",
                            language,
                            "--out",
                            str(detail_file),
                            "--min-sil",
                            "0.3",
                            "--alpha",
                            "0.3",
                            "--pad",
                            "0",
                            "--threads",
                            "1",
                            "--device",
                            "cpu",
                        ],
                    }
                )
                commands.append(
                    {"stage": "adapt-P1", "language": language, "details": str(detail_file), "destination": str(target)}
                )
            commands.append(
                {
                    "stage": "official",
                    "variant": variant,
                    "language": language,
                    "argv": [
                        sys.executable,
                        "-m",
                        "scripts.dais2.score_rttm",
                        "--reference-jsonl",
                        str(reference / "official.jsonl"),
                        "--reference-rttm",
                        str(reference / "reference.rttm"),
                        "--hypothesis-jsonl",
                        str((root if variant == "raw" else target) / "hypothesis.jsonl"),
                        "--hypothesis-rttm",
                        str((root if variant == "raw" else target) / "hypothesis.rttm"),
                        "--output",
                        str(root / f"official.{variant}.json"),
                    ],
                }
            )
            commands.append(
                {
                    "stage": "protocol",
                    "variant": variant,
                    "language": language,
                    "argv": [
                        sys.executable,
                        "-m",
                        "vibevoice_asr.meeting_eval",
                        "--details",
                        str(detail_file),
                        "--reference-seglst",
                        str(reference / "reference.seglst.json"),
                        "--reference-rttm",
                        str(reference / "reference.rttm"),
                        "--uem",
                        str(reference / "reference.uem"),
                        "--language",
                        language,
                        "--qwen-eval-dir",
                        str(qwen_eval),
                        "--output-dir",
                        str(root / f"protocol.{variant}"),
                        "--lenient-parse",
                        "--no-speaker-limit",
                    ],
                }
            )
    return commands


def main():
    """Parse saved outputs, optionally score them; never load a model or allocate GPUs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--details", required=True, type=Path, nargs="+")
    parser.add_argument("--runtime-root", required=True, type=Path)
    parser.add_argument("--scoring-root", required=True, type=Path)
    parser.add_argument("--qwen-eval-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--execute", action="store_true", help="execute CPU scoring, not inference")
    args = parser.parse_args()
    verify_checkout(args.runtime_root, RUNTIME_COMMIT)
    verify_checkout(args.scoring_root, SCORING_COMMIT)
    sys.path.insert(0, str(args.runtime_root / "plugins/vibevoice_asr/src"))
    meeting_eval = importlib.import_module("vibevoice_asr.meeting_eval")
    meeting_eval.LENIENT = True
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("output must be empty")
    manifests, _ = load_manifests(args.prepared / "manifests", args.prepared / "audio")
    summary = adapt(manifests, read_records(args.details), args.output, meeting_eval)
    commands = scoring_commands(args.prepared, args.output, args.runtime_root, args.qwen_eval_dir, LANGUAGES)
    (args.output / "scoring-plan.json").write_text(json.dumps({"coverage": summary, "commands": commands}, indent=2))
    if not args.execute:
        return
    environment = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONPATH": os.pathsep.join(
            [
                str(args.scoring_root),
                str(args.runtime_root / "plugins/vibevoice_asr/src"),
                str(args.runtime_root / "plugins/phimm/src"),
            ]
        ),
    }
    for command in commands:
        if command["stage"] == "adapt-P1":
            language = command["language"]
            selected = {identifier: row for identifier, row in manifests.items() if row["language"] == language}
            adapt(
                selected,
                read_records([Path(command["details"])]),
                Path(command["destination"]),
                meeting_eval,
                single_language=True,
            )
        else:
            subprocess.run(
                ["nice", "-n", "19", "ionice", "-c", "3", *command["argv"]],
                env=environment,
                cwd=args.scoring_root,
                check=True,
            )


if __name__ == "__main__":
    main()
