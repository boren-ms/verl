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

"""Prepare internal DAIS-2 manifests and commands without loading models or GPUs."""

import argparse
import hashlib
import json
import math
import random
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

LANGUAGES = "ar bn de en es fr hi id it ja ko mr pt ru ta te th tl tr vi zh".split()
DATASET_REVISION = "b04d0ef63a803388e4233d8cc0decd71f569563f"
BASE_COMMIT = "fb13aa6fa92444c60124512cff78e1e43920d466"
RUNTIME_COMMIT = "91fa39406da9305ce3ce59525f01d2d1fed4b185"
SCORING_COMMIT = "3064c46beb5b4431eb0cf4719947f45ab8f3d198"
BLOB_ROOT = "az://orngwus2cresco/data/boren/data/verl/vibevoice_asr"
MODELS = {
    "M0": ("moss", BLOB_ROOT + "/base-model-compare/models/moss-10304d92"),
    "PX": ("moss", BLOB_ROOT + "/base-model-compare/models/moss-10304d92"),
    "R-win": ("rwin-s343", BLOB_ROOT + "/diar-grpo-mwin/p3v3/export/p3v3-rwin-20261211-r3-s343"),
    "B0": ("vibevoice", BLOB_ROOT + "/model-d0c9efdb"),
}
INFERENCE_FIELDS = (
    "id",
    "text",
    "language",
    "language_code",
    "duration",
    "duration_s",
    "evaluation_duration_s",
    "dataset_revision",
    "version",
    "overlap_type",
    "clip_overlap_frac",
    "n_speakers",
    "audio_sha256",
    "data_source",
    "validation_role",
    "decoding_mode",
    "mono_mix_policy",
)


def write_jsonl(destination, rows):
    """Write internal, newline-delimited records; never print sample data."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def load_manifests(source, audio_root, verify_audio=False):
    """Require all 21 languages, pinned revisions and valid unique recording IDs."""
    records, hashes = {}, {}
    for language in LANGUAGES:
        manifest = source / f"public-{language}.jsonl"
        payload = manifest.read_bytes()
        hashes[language] = hashlib.sha256(payload).hexdigest()
        count = 0
        for line in payload.decode("utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            identifier = row["id"]
            if (
                not isinstance(identifier, str)
                or not re.fullmatch(r"[A-Za-z0-9._-]+", identifier)
                or identifier in {".", ".."}
                or identifier in records
            ):
                raise ValueError("unsafe or duplicate recording ID")
            duration = row["duration"]
            if (
                isinstance(duration, bool)
                or not isinstance(duration, int | float)
                or not math.isfinite(duration)
                or duration <= 0
            ):
                raise ValueError("invalid recording duration")
            if row["language"] != language or row["dataset_revision"] != DATASET_REVISION:
                raise ValueError("language or dataset revision mismatch")
            if row.get("data_source") != "dais2-public" or row.get("version") not in {"v1", "v2"}:
                raise ValueError("expected a versioned public recording")
            if not re.fullmatch(r"[0-9a-f]{64}", row.get("audio_sha256", "")):
                raise ValueError("missing mixed-audio SHA256")
            audio = audio_root / f"{identifier}.wav"
            if verify_audio:
                with audio.open("rb") as handle:
                    if hashlib.file_digest(handle, "sha256").hexdigest() != row["audio_sha256"]:
                        raise ValueError("mixed-audio checksum mismatch")
            records[identifier] = {
                **{key: row[key] for key in INFERENCE_FIELDS if key in row},
                "audio_path": str(audio.resolve()),
            }
            count += 1
        if not count:
            raise ValueError("empty language manifest")
    return records, hashes


def balanced_shards(rows, seed, workers=8):
    """Reproduce shuffled greedy duration balancing without claiming independent seeds."""
    order = sorted(rows, key=lambda row: row["id"])
    random.Random(seed).shuffle(order)
    shards = [[] for _ in range(workers)]
    loads = [0.0] * workers
    for row in order:
        worker = min(range(workers), key=lambda index: (loads[index], index))
        shards[worker].append(row)
        loads[worker] += row["duration"]
    return shards


def decode_command(system, model, manifest, output, max_duration, seed):
    """Build argument vectors for the fixed, separately checked-out runtime code."""
    if system == "B0":
        return [
            "python",
            "-m",
            "vibevoice_asr.decode",
            "--backend",
            "hf",
            "--model",
            str(model),
            "--manifest",
            str(manifest),
            "--output-dir",
            str(output),
            "--batch-size",
            "1",
            "--audio-workers",
            "1",
            "--audio-loader",
            "official",
            "--attention",
            "flash_attention_2",
            "--seed",
            str(seed),
            "--max-new-tokens",
            "32768",
            "--max-audio-seconds",
            str(max_duration),
            "--loop-recovery",
            "--acoustic-mean",
        ]
    window = max_duration if system == "M0" else 90
    command = [
        "python",
        "-m",
        "vibevoice_asr.moss.window_decode",
        "--model",
        str(model),
        "--manifest",
        str(manifest),
        "--output-dir",
        str(output),
        "--mode",
        "m1" if system == "M0" else "m3b",
        "--window-seconds",
        str(window),
        "--seed",
        "0",
        "--max-new-tokens",
        "65536",
        "--max-model-len",
        "131072" if system == "M0" else "69632",
    ]
    if system != "M0":
        command.extend(["--campplus", str(model.parent / "campplus" / "campplus_cn_en_common.pt")])
    return command


def post_decode_commands(remote_output, model_root):
    """Use frozen M2-on-M3b linking; M0 has one window and B0 needs no linking."""
    commands = []
    for system in ("M0", "PX", "R-win"):
        for repeat in (1, 2):
            root = remote_output / system / f"r{repeat}"
            pattern = str(root / "w*/decode/details.raw.jsonl")
            if system != "M0":
                commands.append(
                    {
                        "system": system,
                        "repeat": repeat,
                        "requires_gpu": True,
                        "argv": [
                            "python",
                            "-m",
                            "vibevoice_asr.moss.session_merge",
                            pattern,
                            "--campplus",
                            str(model_root / "campplus/campplus_cn_en_common.pt"),
                            "--out-m2",
                            str(root / "link-m2"),
                            "--thresholds",
                            "0.4",
                            "--device",
                            "cuda",
                        ],
                    }
                )
            command = ["python", "-m", "vibevoice_asr.moss.convert", pattern, str(root / "details.jsonl")]
            if system != "M0":
                command.extend(["--speaker-map", str(root / "link-m2/speaker_map.thr0.4.json")])
            commands.append({"system": system, "repeat": repeat, "requires_gpu": False, "argv": command})
    return commands


def prepare(source, audio_root, model_root, output, remote_output, expected_recordings=1413, verify_audio=False):
    """Build 64 shard tasks only; no allocation, remote command or model execution."""
    records, hashes = load_manifests(source, audio_root, verify_audio)
    if len(records) != expected_recordings:
        raise ValueError("unexpected recording count")
    if output.exists() and any(output.iterdir()):
        raise ValueError("output must be empty")
    max_duration = math.ceil(max(row["duration"] for row in records.values())) + 1
    tasks = []
    for system, (model_name, _) in MODELS.items():
        for repeat in (1, 2):
            shard_seed = repeat if system != "B0" else repeat - 1
            for worker, shard in enumerate(balanced_shards(list(records.values()), shard_seed)):
                if not shard:
                    raise ValueError("all eight workers must have recordings")
                relative = Path(system) / f"r{repeat}" / f"w{worker}"
                write_jsonl(output / relative / "manifest.jsonl", shard)
                target = remote_output / relative
                tasks.append(
                    {
                        "system": system,
                        "repeat": repeat,
                        "worker": worker,
                        "decode_seed": 0 if system != "B0" else repeat - 1,
                        "shard_seed": shard_seed,
                        "recordings": len(shard),
                        "audio_seconds": sum(row["duration"] for row in shard),
                        "manifest": str(target / "manifest.jsonl"),
                        "output": str(target / "decode"),
                        "env": {
                            "CUDA_VISIBLE_DEVICES": str(worker),
                            "HF_HUB_OFFLINE": "1",
                            "TOKENIZERS_PARALLELISM": "false",
                            "OMP_NUM_THREADS": "1",
                            **(
                                {
                                    "VLLM_PLUGINS": "moss_td",
                                    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                                    "MOSS_TD_MAX_AUDIO_S": str(max_duration if system == "M0" else 200),
                                }
                                if system != "B0"
                                else {}
                            ),
                        },
                        "argv": decode_command(
                            system,
                            model_root / model_name,
                            target / "manifest.jsonl",
                            target / "decode",
                            max_duration,
                            repeat - 1,
                        ),
                    }
                )
    plan = {
        "created_at_pst": datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M:%S PST"),
        "base_commit": BASE_COMMIT,
        "runtime_commit": RUNTIME_COMMIT,
        "scoring_commit": SCORING_COMMIT,
        "dataset_revision": DATASET_REVISION,
        "manifest_sha256": hashes,
        "audio_verified_locally": verify_audio,
        "recordings": len(records),
        "audio_hours": sum(row["duration"] for row in records.values()) / 3600,
        "languages": LANGUAGES,
        "gpu_allocation_confirmed": False,
        "budget_gpu_hours": 192,
        "requires_throughput_smoke_before_full_run": True,
        "model_sources": {system: blob for system, (_, blob) in MODELS.items()},
        "model_provenance_verified": False,
        "tasks": tasks,
        "post_decode_commands": post_decode_commands(remote_output, model_root),
        "postprocessing": {"P1": {"commit": RUNTIME_COMMIT, "min_sil": 0.3, "alpha": 0.3, "pad": 0}},
        "notes": [
            "MOSS repeats change sharding/batch composition, not greedy seed.",
            "M0 is one whole-recording m1 window; no memory and no speaker linking.",
            "PX/R-win require existing M2-on-M3b linking at fixed threshold 0.4.",
            "Never rank _protocol/P1 scores against raw official leaderboard values.",
            "Verify all model assets and runtime provenance before any GPU execution.",
        ],
    }
    (output / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return plan


def main():
    """Accept paths for a future allocated node, without contacting that node."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", required=True, type=Path)
    parser.add_argument("--audio-root", required=True, type=Path)
    parser.add_argument("--model-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--remote-output", required=True, type=Path)
    parser.add_argument("--verify-audio", action="store_true")
    args = parser.parse_args()
    plan = prepare(
        args.manifests,
        args.audio_root,
        args.model_root,
        args.output,
        args.remote_output,
        verify_audio=args.verify_audio,
    )
    print(json.dumps({key: plan[key] for key in ("recordings", "audio_hours", "gpu_allocation_confirmed")}))


if __name__ == "__main__":
    main()
