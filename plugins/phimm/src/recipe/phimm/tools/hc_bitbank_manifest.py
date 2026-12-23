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
"""Convert a fixed HumanCaption JSONL subset to per-record Bitbank byte references."""

import argparse
import gzip
import hashlib
import json
import socket
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import blobfile as bf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--input-sha256", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--audio-root", required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--index-only", action="store_true")
    args = parser.parse_args()
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    chunks = json.loads(Path(args.selection).read_text())["chunks"]
    cache = root / "audio_byte_indexes"
    cache.mkdir(exist_ok=True)
    started = time.time()

    def index_chunk(chunk):
        name, count = chunk["name"], chunk["count"]
        target = cache / (name + ".json")
        if target.exists():
            record = json.loads(target.read_text())
            assert record["count"] == count and record["bytes"] == chunk["objects"]["audio"]["bytes"]
            return name, record["offsets"]
        path = args.audio_root.rstrip("/") + "/" + name + ".audio"
        entries = []
        # Avoid prefetching encoded audio while traversing the record headers.
        with bf.BlobFile(path, "rb", streaming=True, buffer_size=8) as stream:
            assert stream.read(5).lower() == b"audio", name
            assert struct.unpack("<I", stream.read(4))[0] == 1, name
            for i in range(count):
                index, size = struct.unpack("<II", stream.read(8))
                assert index == i and size > 0, (name, i)
                entries.append([stream.tell(), size])
                stream.seek(size, 1)
            total_bytes = stream.tell()
            assert total_bytes == chunk["objects"]["audio"]["bytes"], name
        target.write_text(json.dumps({"chunk": name, "count": count, "bytes": total_bytes, "offsets": entries}) + "\n")
        return name, entries

    if args.processes > 1 and not args.index_only:

        def run_shard(i):
            command = [
                sys.executable,
                __file__,
                "--selection",
                args.selection,
                "--input-jsonl",
                args.input_jsonl,
                "--input-sha256",
                args.input_sha256,
                "--output-dir",
                args.output_dir,
                "--audio-root",
                args.audio_root,
                "--workers",
                str(args.workers),
                "--num-shards",
                str(args.processes),
                "--shard-index",
                str(i),
                "--index-only",
            ]
            subprocess.run(command, check=True)

        with ThreadPoolExecutor(max_workers=args.processes) as pool:
            list(pool.map(run_shard, range(args.processes)))

    indexes = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        assigned = chunks[args.shard_index :: args.num_shards]
        futures = [pool.submit(index_chunk, chunk) for chunk in assigned]
        for i, future in enumerate(as_completed(futures), 1):
            name, entries = future.result()
            indexes[name] = entries
            if i % 20 == 0:
                print(f"Indexed {i}/{len(chunks)} chunks", flush=True)
    if args.index_only:
        return
    index_path = root / "audio_byte_indexes.json.gz"
    with gzip.GzipFile(str(index_path), "wb", mtime=0) as target:
        target.write(json.dumps(indexes, separators=(",", ":")).encode())
    output = root / "enhc_1k.jsonl"
    digest = hashlib.sha256()
    nrows = 0
    next_index = {chunk["name"]: 0 for chunk in chunks}
    with bf.BlobFile(args.input_jsonl, "rb", streaming=True) as source, output.open("wb") as target:
        for line in source:
            digest.update(line)
            row = json.loads(line)
            name, i = row["chunk_name"], row["chunk_index"]
            assert name in indexes and i == next_index[name]
            next_index[name] += 1
            offset, size = indexes[name][i]
            row.pop("audio_chunk", None)
            row["audio_path"] = f"{args.audio_root.rstrip('/')}/{name}.audio!{offset}:{size}"
            target.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode())
            nrows += 1
    assert digest.hexdigest() == args.input_sha256, "Original JSONL checksum mismatch"
    assert all(next_index[c["name"]] == c["count"] for c in chunks)
    assert nrows == sum(c["count"] for c in chunks)
    compressed = Path(str(output) + ".gz")
    with output.open("rb") as source, gzip.GzipFile(str(compressed), "wb", mtime=0) as target:
        import shutil

        shutil.copyfileobj(source, target)
    receipt = {
        "host": socket.gethostname(),
        "rows": nrows,
        "chunks": len(chunks),
        "elapsed_seconds": time.time() - started,
        "input_jsonl": args.input_jsonl,
        "input_sha256": digest.hexdigest(),
        "format": "audio_path: chunk.audio!byte_offset:byte_length",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "files": {
            p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in [output, compressed, index_path]
        },
    }
    (root / "remote_generation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
