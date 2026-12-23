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
"""Prepare official BUT ReverbDB RIR WAVs as a seekable ZIP and audited manifest.

Download BUT_ReverbDB_rel_19_06_RIR-Only.tgz from the official website first.
Only measured RIR WAVs enter the bundle; environmental noise is excluded.
The WAV bytes and their original sample rates are preserved without conversion.
"""

import argparse
import hashlib
import io
import json
import pathlib
import struct
import tarfile
import zipfile

import numpy as np
import soundfile as sf

SOURCE_URL = "https://merlin.fit.vutbr.cz/ReverbDB/BUT_ReverbDB_rel_19_06_RIR-Only.tgz"
SOURCE_PAGE = "https://speech.fit.vut.cz/software/but-speech-fit-reverb-database"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def prepare(archive, output, reference_root=None):
    output.mkdir(parents=True, exist_ok=True)
    bundle = output / "rirs.zip"
    if bundle.exists() or (output / "manifest.jsonl").exists():
        raise FileExistsError("Use a fresh output directory to avoid overwriting a prepared RIR set")
    metadata = {}
    with tarfile.open(archive, "r|gz") as source, zipfile.ZipFile(bundle, "w", zipfile.ZIP_STORED) as target:
        for member in source:
            path = pathlib.PurePosixPath(member.name)
            if not member.isfile() or path.suffix.lower() != ".wav" or "RIR" not in path.parts:
                continue
            if path.is_absolute() or ".." in path.parts or member.size > 64 * 1024 * 1024:
                raise ValueError(f"Unsafe or unexpectedly large RIR member: {member.name}")
            raw = source.extractfile(member).read()
            audio, rate = sf.read(io.BytesIO(raw), dtype="float64")
            if (
                audio.ndim != 1
                or not audio.size
                or audio.size > rate * 30
                or not np.isfinite(audio).all()
                or not np.dot(audio, audio) > 0
            ):
                raise ValueError(f"Invalid measured RIR: {member.name}")
            name = path.as_posix()
            if name in metadata:
                raise ValueError(f"Duplicate RIR member: {name}")
            metadata[name] = {
                "source_member": member.name,
                "room": path.parts[0],
                "sample_rate": rate,
                "frames": len(audio),
                "duration_seconds": len(audio) / rate,
                "peak_sample": int(np.argmax(np.abs(audio))),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
            }
            target.writestr(name, raw)
    if not metadata:
        raise ValueError("Archive contains no measured RIR WAV files")
    reference = (reference_root.rstrip("/") + "/rirs.zip") if reference_root else str(bundle.resolve())
    rows = []
    with zipfile.ZipFile(bundle) as index, bundle.open("rb") as stream:
        for info in sorted(index.infolist(), key=lambda item: item.filename):
            stream.seek(info.header_offset)
            header = stream.read(30)
            assert header[:4] == b"PK\x03\x04"
            filename_size, extra_size = struct.unpack_from("<HH", header, 26)
            offset = info.header_offset + 30 + filename_size + extra_size
            stream.seek(offset)
            raw = stream.read(info.file_size)
            meta = metadata[info.filename]
            assert hashlib.sha256(raw).hexdigest() == meta["sha256"]
            rows.append({"audio_path": f"{reference}!{offset}:{info.file_size}", **meta})
    (output / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    provenance = {
        "source_url": SOURCE_URL,
        "source_page": SOURCE_PAGE,
        "license_as_listed_by_official_page": "CC BY 4.0",
        "citation": (
            "Szőke et al., Building and Evaluation of a Real Room Impulse Response Dataset, "
            "2019, DOI:10.1109/JSTSP.2019.2917582"
        ),
        "archive_sha256": sha256_file(archive),
        "archive_bytes": archive.stat().st_size,
        "bundle_sha256": sha256_file(bundle),
        "bundle_bytes": bundle.stat().st_size,
        "manifest_sha256": sha256_file(output / "manifest.jsonl"),
        "rir_count": len(rows),
        "rooms": sorted({row["room"] for row in rows}),
        "sample_rates": sorted({row["sample_rate"] for row in rows}),
        "processing": (
            "Original mono WAV bytes preserved; RIR directories only; every stored-byte range and SHA256 verified"
        ),
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (output / "ATTRIBUTION.txt").write_text(
        "BUT ReverbDB — Brno University of Technology, BUT Speech@FIT.\n"
        "Official dataset page lists CC BY 4.0. Attribute the authors and dataset when redistributing.\n"
        + SOURCE_PAGE
        + "\n"
        + provenance["citation"]
        + "\nPrepared bundle retains original RIR WAV bytes; background noise is excluded.\n"
    )
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=pathlib.Path)
    parser.add_argument("--output-dir", required=True, type=pathlib.Path)
    parser.add_argument("--reference-root", help="Stable blob directory for bundle references in manifest rows")
    args = parser.parse_args()
    print(json.dumps(prepare(args.archive, args.output_dir, args.reference_root), indent=2))


if __name__ == "__main__":
    main()
