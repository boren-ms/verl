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
"""Prefetch the selected Orange directories into the standard ASR audio cache."""

import argparse
import concurrent.futures
import hashlib
import json
import subprocess
from functools import partial
from pathlib import Path

import blobfile as bf
import soundfile as sf

from verl.audio_cache import local_audio_source

HERE = Path(__file__).resolve().parent


def prefetch(entry, source_headers):
    remote = entry["source_manifest"].removesuffix("test.jsonl")
    local = Path(local_audio_source(remote))
    subprocess.run(["bbb", "sync", "--concurrency", "32", remote, str(local) + "/"], check=True, capture_output=True)
    original = (local / "test.jsonl").read_bytes()
    assert hashlib.sha256(original).hexdigest() == entry["source_sha256"]
    with bf.BlobFile(entry["manifest"], "rb") as stream:
        raw = stream.read()
    assert hashlib.sha256(raw).hexdigest() == entry["manifest_sha256"]
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    sizes, durations = [], []
    for row in rows:
        assert len(row["audio_path"]) == 1
        path = Path(local_audio_source(row["audio_path"][0]))
        sizes.append(path.stat().st_size)
        info = sf.info(path)
        assert info.channels == 1 and 0 < info.duration <= 30, (str(path), info)
        if source_headers:
            name = row["audio_path"][0].split("/speech/", 1)[1]
            source = source_headers[name]
            assert (info.frames, info.samplerate, info.channels) == (
                source["frames"],
                source["rate"],
                source["channels"],
            )
            with path.open("rb") as stream:
                assert hashlib.sha256(stream.read(4096)).hexdigest() == source["header_sha256"]
        durations.append(info.duration)
    assert len(rows) == entry["recordings"]
    result = dict(
        dataset=entry["Dataset"],
        recordings=len(rows),
        audio_bytes=sum(sizes),
        max_seconds=max(durations),
        min_seconds=min(durations),
        total_seconds=sum(durations),
        source_manifest_sha256=hashlib.sha256(original).hexdigest(),
        derived_manifest_sha256=hashlib.sha256(raw).hexdigest(),
        source_audio_headers_matched=bool(source_headers),
        local_directory=str(local),
    )
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-audit", type=Path, help="Original source audio_header_audit.json")
    parser.add_argument(
        "--exclude", action="append", default=[], help="Exact dataset to defer while its transfer finishes"
    )
    args = parser.parse_args()
    catalog = json.loads((HERE / "catalog.json").read_text())
    assert set(args.exclude) <= {d["Dataset"] for d in catalog["datasets"]}
    entries = [d for d in catalog["datasets"] if d["Dataset"] not in args.exclude]
    source_headers = {}
    if args.source_audit:
        audit = json.loads(args.source_audit.read_text())
        source_headers = {row["name"]: row for row in audit["entries"]}
        assert len(source_headers) == audit["audio_count"] == catalog["recordings"]
    with concurrent.futures.ThreadPoolExecutor(4) as executor:
        results = list(executor.map(partial(prefetch, source_headers=source_headers), entries))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(datasets=results, excluded=args.exclude), indent=2) + "\n")


if __name__ == "__main__":
    main()
