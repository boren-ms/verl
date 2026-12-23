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
"""Build new full EUR manifests from hash-pinned original and paired references."""

import argparse
import hashlib
import json
import re
from pathlib import Path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_rows(path, expected_hash):
    if sha256(path) != expected_hash:
        raise ValueError(f"Source hash mismatch: {path}")
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--remote-root", required=True)
    args = parser.parse_args()
    if args.output_root.exists():
        parser.error("output directory already exists; choose a new path")
    frozen = json.loads((args.input_root / "changed_summary.json").read_text())
    transformation = json.loads((args.input_root / "transformation.json").read_text())
    pattern = re.compile(transformation["regex"], transformation["flags"])
    for before, after in transformation["checks"].items():
        if pattern.sub(lambda match: match["amount"] + " euros", before) != after:
            raise ValueError(f"Transformation check failed: {before}")
    expected_counts = {
        "earnings_org": 24868,
        "earnings_sc23": 22481,
        "quartr_b2_1st74_org": 9435,
        "quartr_b2_1st74_sc23": 9219,
    }
    if {item["source"] for item in frozen["sources"]} != set(expected_counts):
        raise ValueError("Expected the four frozen Earnings/Quartr sources")
    prepared, changes = [], []
    for source in frozen["sources"]:
        name = source["source"]
        filename = name + ".jsonl"
        original = args.input_root / "original" / filename
        rows = checked_rows(original, source["original_sha256"])
        full = checked_rows(args.input_root / "euros" / filename, source["updated_full_sha256"])
        paired_original = checked_rows(
            args.input_root / "changed_original" / filename, source["versions"]["original"]["sha256"]
        )
        paired_euros = checked_rows(args.input_root / "changed_euros" / filename, source["versions"]["euros"]["sha256"])
        if len(rows) != expected_counts[name] or len(full) != len(rows):
            raise ValueError(f"Full source row count mismatch: {name}")
        selected_original, selected_euros, output = [], [], []
        spans = 0
        for index, (line, row, reference) in enumerate(
            zip(original.read_bytes().splitlines(keepends=True), rows, full, strict=True)
        ):
            text, count = pattern.subn(lambda match: match["amount"] + " euros", row["text"])
            updated = {**row, "text": text}
            if updated != reference:
                raise ValueError(f"Frozen full-reference mismatch: {name} row {index}")
            if pattern.search(text):
                raise ValueError(f"Non-idempotent transformation: {name} row {index}")
            if count:
                selected_original.append(row)
                selected_euros.append(updated)
                changes.append(
                    {"source": name, "row_index": index, "before": row["text"], "after": text, "spans": count}
                )
                output.append((json.dumps(updated, ensure_ascii=False) + "\n").encode())
                spans += count
            else:
                output.append(line)
        if selected_original != paired_original or selected_euros != paired_euros:
            raise ValueError(f"Changed-only paired membership mismatch: {name}")
        if len(selected_euros) != source["records"] or spans != source["replacement_spans"]:
            raise ValueError(f"Changed row/span count mismatch: {name}")
        prepared.append((source, b"".join(output), len(rows), spans))
    args.output_root.mkdir(parents=True)
    report = {"dataset_version": args.output_root.name, "remote_root": args.remote_root.rstrip("/"), "sources": []}
    for source, content, rows, spans in prepared:
        path = args.output_root / (source["source"] + ".jsonl")
        with path.open("xb") as handle:
            handle.write(content)
        report["sources"].append(
            {
                "source": source["source"],
                "records": rows,
                "changed_records": source["records"],
                "replacement_spans": spans,
                "original_uri": source["original_uri"],
                "original_sha256": source["original_sha256"],
                "sha256": sha256(path),
                "uri": report["remote_root"] + "/" + path.name,
            }
        )
    report.update(
        {
            "records": sum(item["records"] for item in report["sources"]),
            "changed_records": len(changes),
            "replacement_spans": sum(item["spans"] for item in changes),
            "modified_field": "text",
            "audio_order_and_other_fields_preserved": True,
            "unchanged_lines_byte_identical": True,
            "frozen_full_and_changed_only_references_verified": True,
            "training_scope": "Verb only; Display sources and validation remain original",
        }
    )
    with (args.output_root / "changes.jsonl").open("x") as handle:
        for change in changes:
            handle.write(json.dumps(change, ensure_ascii=False) + "\n")
    with (args.output_root / "transformation.json").open("x") as handle:
        handle.write(json.dumps(transformation, indent=2) + "\n")
    with (args.output_root / "summary.json").open("x") as handle:
        handle.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
