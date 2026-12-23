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
"""Prepare only missing clip manifests using MoE's exact Smart VAD algorithm.

Existing segment manifests are never replaced. Audio and references are not
modified. Missing sources and VAD errors remain explicit failures.
"""

import argparse
import concurrent.futures
import hashlib
import importlib
import json
import os
import pathlib
import subprocess
import sys
import threading
import traceback
import types

import blobfile as bf

HERE = pathlib.Path(__file__).resolve().parent
DERIVED_ROOT = "az://orngwus2cresco/data/boren/data/Evaluation/dtest_tiers_20261203_segments_v1"
LOCAL = threading.local()
CPU = threading.Semaphore(8)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write_bytes_atomic(path, value):
    """Keep the last complete artifact if a host or process stops mid-write."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def write_json_atomic(path, value):
    write_bytes_atomic(path, (json.dumps(value, indent=2) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=pathlib.Path, required=True)
    parser.add_argument("--moe-root", type=pathlib.Path, required=True)
    parser.add_argument(
        "--vad-model",
        type=pathlib.Path,
        default=HERE.parents[1] / "src/recipe/phimm/utils/svad/resource/svad_seq_quant.onnx",
    )
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    import numpy as np
    import onnxruntime as ort

    root = args.run_root / "derived_segments"
    root.mkdir(exist_ok=True, parents=True)
    model = root / "svad_seq_quant.onnx"
    if not model.exists():
        model.write_bytes(args.vad_model.read_bytes())
    code = args.moe_root / "phyagi/eval/tasks/audio/chunk"
    package = types.ModuleType("tier_moe_chunk")
    package.__path__ = [str(code)]
    sys.modules[package.__name__] = package
    SVadChunker = importlib.import_module("tier_moe_chunk.svad").SVadChunker

    class BoundedCPUChunker(SVadChunker):
        def _get_session(self, path):
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 1
            return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    provenance = dict(
        model_path=str(args.vad_model.resolve()),
        model_sha256=sha(model.read_bytes()),
        max_seconds_general=30,
        max_seconds_entity=40,
        source_revision=subprocess.check_output(
            ["git", "-C", str(args.moe_root), "rev-parse", "HEAD"], text=True
        ).strip(),
        source_sha256={name: sha((code / name).read_bytes()) for name in ("svad.py", "featurizer.py")},
        onnxruntime=ort.__version__,
        inference_threads=1,
        note=(
            "Unmodified MoE SVAD algorithm; CPU session thread count bounded. "
            "Newly generated boundaries are not proved identical to historical reference decoding."
        ),
    )
    write_json_atomic(root / "provenance.json", provenance)
    catalog = json.loads((HERE / "catalog.json").read_text())
    selected = []
    for entry in catalog["datasets"]:
        cached = args.run_root / "prepared" / entry["tier"] / entry["data_source"]
        if not (cached / "receipt.json").exists():
            continue
        receipt = json.loads((cached / "receipt.json").read_text())
        if (
            receipt["status"] == "FAILED"
            and "FileNotFoundError" in receipt["traceback"]
            and entry["source_manifest"] in receipt["traceback"]
        ):
            assert (cached / "reference_manifest.jsonl").exists(), "Original reference is required"
            selected.append(entry)

    def build_parent(parent, entry, max_seconds):
        audio_uri = entry["reference_root"] + "/" + entry["domain"] + "/wav/" + pathlib.Path(parent["WavPath"]).name
        raw = bf.BlobFile(audio_uri, "rb").read()
        decoded = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-threads",
                "1",
                "-i",
                "pipe:0",
                "-f",
                "s16le",
                "-acodec",
                "pcm_s16le",
                "-ac",
                "1",
                "-ar",
                "16000",
                "pipe:1",
            ],
            input=raw,
            capture_output=True,
            check=True,
            timeout=180,
        ).stdout
        audio = np.frombuffer(decoded, np.int16).flatten().astype(np.float32) / 32768.0
        assert len(audio) > 0
        if not hasattr(LOCAL, "chunkers"):
            LOCAL.chunkers = {}
        with CPU:
            if max_seconds not in LOCAL.chunkers:
                LOCAL.chunkers[max_seconds] = BoundedCPUChunker(max_len_sec=max_seconds, onnx_model_path=str(model))
            spans = LOCAL.chunkers[max_seconds].chunk(audio, 16000)
        assert spans and all(
            0 <= start < end <= len(audio) / 16000 + 0.02 and end - start <= 60 for start, end in spans
        )
        clips = [
            dict(
                parent,
                WavPath=f"{audio_uri}#{start}:{end}",
                parent_audio_path=audio_uri,
                seg_index=i,
                n_segments=len(spans),
                seg_start=start,
                seg_end=end,
            )
            for i, (start, end) in enumerate(spans)
        ]
        return clips, dict(
            id=parent["UUID"], audio_uri=audio_uri, audio_sha256=sha(raw), samples_16k=len(audio), spans=spans
        )

    def build_dataset(entry):
        directory = root / entry["data_source"]
        directory.mkdir(exist_ok=True)
        receipt_path = directory / "receipt.json"
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if receipt["status"] == "PUBLISHED_VERIFIED":
                assert sha((directory / "segments.jsonl").read_bytes()) == receipt["sha256"]
                return receipt
            # A failed VAD/audio operation needs diagnosis, not an automatic
            # second attempt hidden inside a later preparation pass.
            print(json.dumps({"data_source": entry["data_source"], "status": "FAILED_REQUIRES_DIAGNOSIS"}), flush=True)
            return receipt
        receipt = dict(
            data_source=entry["data_source"], tier=entry["tier"], original_missing_uri=entry["source_manifest"]
        )
        try:
            path = args.run_root / "prepared" / entry["tier"] / entry["data_source"] / "reference_manifest.jsonl"
            parents = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
            assert parents and len({p["UUID"] for p in parents}) == len(parents)
            max_seconds = 40 if "_entity_" in entry["domain"].lower() else 30
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                results = list(executor.map(lambda parent: build_parent(parent, entry, max_seconds), parents))
            rows = [clip for clips, _ in results for clip in clips]
            raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
            write_bytes_atomic(directory / "segments.jsonl", raw)
            write_json_atomic(directory / "audio_provenance.json", [evidence for _, evidence in results])
            uri = f"{DERIVED_ROOT}/{entry['data_locale']}/{entry['domain']}/test.jsonl"
            if bf.exists(uri):
                assert sha(bf.BlobFile(uri, "rb").read()) == sha(raw), "Existing derived segments changed"
            else:
                with bf.BlobFile(uri, "wb") as stream:
                    stream.write(raw)
            assert sha(bf.BlobFile(uri, "rb").read()) == sha(raw)
            receipt.update(
                status="PUBLISHED_VERIFIED",
                uri=uri,
                sha256=sha(raw),
                parents=len(parents),
                segments=len(rows),
                reference_sha256=sha(path.read_bytes()),
                provenance=provenance,
            )
        except Exception:
            receipt.update(status="FAILED", traceback=traceback.format_exc())
        write_json_atomic(receipt_path, receipt)
        print(json.dumps({k: receipt[k] for k in ("data_source", "status")}), flush=True)
        return receipt

    print(f"Building {len(selected)} missing segment manifests", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        receipts = list(executor.map(build_dataset, selected))
    write_json_atomic(root / "last_inventory.json", receipts)
    if any(r["status"] == "FAILED" for r in receipts):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
