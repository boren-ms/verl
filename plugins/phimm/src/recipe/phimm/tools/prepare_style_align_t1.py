#!/usr/bin/env python3
# Copyright 2026 Individual Contributor: Boren
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Prepare immutable T1 training manifests, with an auditable text-only diff.

Fisher manifests contain exactly their epoch quotas, including exactly 2,000
rows containing 'em each. The unchanged recipe mixer therefore consumes every
selected row once. No evaluation manifests or audio fields are modified.
"""

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

STAR = re.compile(r"(?<!\*)\*(?!\*)")
TIL = re.compile(r"(?<![\w'])'til\b|\btill\b", re.IGNORECASE)
EM = re.compile(r"(?<!\w)'em\b", re.IGNORECASE)
# Cash-register usages manually reviewed in the original manifests. Use exact
# text spans, rather than excluding every 'the till' (some are disfluencies).
NOUN_PHRASES = ("hand in the till", "stealing from the till", "paid at the till")
SOURCES = (
    "earnings_org",
    "earnings_sc23",
    "fl_org",
    "fl_sc23",
    "fisher_org",
    "fisher_sc23",
    "quartr_b2_1st74_org",
    "quartr_b2_1st74_sc23",
)
QUOTAS = {"fisher_org": 25995, "fisher_sc23": 25994}


def rewrite(text):
    """Return rewritten text and per-rule occurrence counts, preserving nouns."""
    protected = {m.end() - 4 for phrase in NOUN_PHRASES for m in re.finditer(re.escape(phrase), text, re.IGNORECASE)}
    counts = Counter()

    def replace_til(match):
        if match.start() in protected:
            counts["noun_excluded"] += 1
            return match.group()
        counts["R3"] += 1
        return "til"

    result = TIL.sub(replace_til, text)
    result, counts["R2"] = STAR.subn(" star ", result)
    # Insert spaces around symbols (including *9), but preserve all unrelated
    # whitespace; only the immediate symbol replacement may add double spaces.
    return result, counts


def prepare(source_dir, output_dir, seed=42):
    """Write new manifests and complete change/sampling evidence; refuse overwrite."""
    output_dir.mkdir(parents=True, exist_ok=False)
    stats = {"seed": seed, "sources": {}, "examples": {"R2": [], "R3": []}}
    for source in SOURCES:
        path = source_dir / f"{source}.jsonl"
        counts = Counter()
        rows = []
        selected_ids = []
        for line in path.open():
            row = json.loads(line)
            before = row["text"]
            row["text"], changes = rewrite(before)
            counts.update(changes)
            for rule in ("R2", "R3"):
                if changes[rule]:
                    counts[f"{rule}_rows"] += 1
                    if len(stats["examples"][rule]) < 10:
                        stats["examples"][rule].append(
                            {"source": source, "id": row["id"], "before": before, "after": row["text"]}
                        )
            rows.append(row)
        counts["input_rows"] = len(rows)
        if source in QUOTAS:
            positive = [i for i, row in enumerate(rows) if EM.search(row["text"])]
            negative = [i for i, row in enumerate(rows) if not EM.search(row["text"])]
            rng = random.Random(seed)
            chosen = sorted(rng.sample(positive, 2000) + rng.sample(negative, QUOTAS[source] - 2000))
            counts["R4_eligible_rows"] = len(positive)
            counts["R4_selected_em_rows"] = 2000
            rows = [rows[i] for i in chosen]
            selected_ids = [row["id"] for row in rows]
            assert sum(bool(EM.search(row["text"])) for row in rows) == 2000
        dest = output_dir / path.name
        with dest.open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        counts["output_rows"] = len(rows)
        stats["sources"][source] = {
            **counts,
            "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "output_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        }
        if selected_ids:
            (output_dir / f"{source}.selected_ids.json").write_text(json.dumps(selected_ids) + "\n")
    (output_dir / "changes.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
    return stats


def main():
    """Parse explicit input/output directories and prepare T1 only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.source_dir, args.output_dir, args.seed)


if __name__ == "__main__":
    main()
