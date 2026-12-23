#!/usr/bin/env python3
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
"""Convert the First74 delivery TSV to training JSONL, preserving source metadata.

Run with the repo's Python environment. --source-list is the machine-readable
JSON output of azcopy list for the transferred delivery directory.
Publish the resulting JSONL and provenance with azcopy after validation.
"""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsv", type=Path, required=True)
    parser.add_argument("--source-list", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    inventory = {}
    for line in args.source_list.read_text().splitlines():
        entry = json.loads(line)
        if entry.get("MessageType") == "ListObject":
            item = json.loads(entry["MessageContent"])
            inventory[item["Path"]] = int(item["ContentLength"])
    with args.tsv.open(encoding="utf-8-sig", newline="") as stream:
        source = list(csv.DictReader(stream, delimiter="\t"))
    rows, seen = [], set()
    for index, row in enumerate(source, 2):
        audio = row["Audio"].replace("\\", "/")
        match = re.fullmatch(r"audio/(event_(\d+)_seg\d+(?:_[\w.-]+)?)\.wav", audio)
        duration = float(row["Duration_Seconds"])
        if not match or audio in seen or audio not in inventory:
            raise ValueError(f"Invalid, duplicate, or missing audio at TSV line {index}: {audio}")
        if not row["Transcription"].strip() or not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"Empty transcription or invalid duration at TSV line {index}")
        seen.add(audio)
        rows.append(
            {
                **row,
                "id": match[1],
                "event_id": match[2],
                "audio_path": audio,
                "audio_length": duration,
                "display_ne_tagged": row["Transcription"],
            }
        )
    if not rows:
        raise ValueError("Empty delivery TSV")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "quartr_b2_1st74.jsonl"
    with output.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    provenance = {
        "dataset": "quartr_b2_1st74",
        "orange_prefix": "az://orngwus2cresco/data/speech/users/qimiao/"
        "EarningsCall_Quartr_FY27_Batch2_Partial_First74/",
        "source_tsv": {"name": "delivery_segments_final.tsv", "sha256": sha256(args.tsv)},
        "jsonl": {"name": output.name, "sha256": sha256(output), "bytes": output.stat().st_size},
        "records": len(rows),
        "events": len({row["event_id"] for row in rows}),
        "hours": sum(row["audio_length"] for row in rows) / 3600,
        "review_status": dict(Counter(row["Review_Status"] for row in rows)),
        "audio_edited_rows": sum(bool(row["Audio_Edit"]) for row in rows),
        "transcript_edited_rows": sum(bool(row["Transcript_Edit"]) for row in rows),
        "unreferenced_wav_files": sorted(p for p in inventory if p.endswith(".wav") and p not in seen),
        "policy": "All TSV rows retained in delivery order with all original columns unchanged. "
        "Audio paths normalized to forward slashes; tagged transcripts cleaned by training YAML.",
    }
    (args.output_dir / "quartr_b2_1st74.provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
