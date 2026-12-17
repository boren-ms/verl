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

"""Validate all prepared references and compare public English with the legacy manifest."""

import argparse
import csv
import json
import math
from pathlib import Path

from scripts.dais2.prepare_testsets import LANGUAGES
from scripts.dais2.score_rttm import aggregate, read_records, score_files

SELF_SCORE_ABSOLUTE_TOLERANCE = 1e-12


def check_self_scores(language, metrics):
    """Allow only floating-point roundoff while retaining the original scores."""
    for metric, score in metrics.items():
        expected = 1 if metric == "sca" else 0
        if not math.isclose(score["value"], expected, rel_tol=0, abs_tol=SELF_SCORE_ABSOLUTE_TOLERANCE):
            raise ValueError(f"reference self-score mismatch: {language} {metric} {score}")


def known_self_score_unavailable(records, references):
    """Retain official cp ineligibility without accepting missing text or timing."""
    unavailable = []
    for row in records:
        if not row["unavailable"]:
            continue
        texts = references[row["id"]].get("text_by_speaker")
        if (
            set(row["unavailable"]) != {"cp_text"}
            or not isinstance(texts, dict)
            or sum(bool(text) for text in texts.values()) >= 2
        ):
            raise ValueError("unexpected reference self-score unavailable: {}".format(row["id"]))
        unavailable.append({"id": row["id"], "unavailable": row["unavailable"]})
    return unavailable


def english_overlap(prepared, legacy_manifest):
    """Report ID and available exact audio hash matches without fuzzy claims."""
    public = read_records(prepared / "manifests/public-en.jsonl")
    legacy = read_records(legacy_manifest)
    by_hash = {}
    for identifier, row in public.items():
        for digest in [row["audio_sha256"], *row["source_audio_sha256"].values()]:
            by_hash.setdefault(digest, set()).add(identifier)
    id_matches = sorted(public.keys() & legacy.keys())
    hash_matches = []
    hash_available = 0
    for identifier, row in legacy.items():
        candidates = [row.get(field) for field in ("audio_sha256", "sha256", "mono_mix_sha256")]
        candidates = [digest for digest in candidates if isinstance(digest, str) and len(digest) == 64]
        if candidates:
            hash_available += 1
        matches = sorted({match for digest in candidates for match in by_hash.get(digest, set())})
        if matches:
            hash_matches.append({"legacy_id": identifier, "public_ids": matches})
    return {
        "public_en_recordings": len(public),
        "legacy_recordings": len(legacy),
        "id_matches": id_matches,
        "hash_comparable_legacy_recordings": hash_available,
        "hash_matches": hash_matches,
        "limitation": "Missing legacy SHA256 is not a nonmatch; WAV re-encoding changes byte hashes.",
    }


def validate(prepared, destination, leaderboard_counts=None, legacy_manifest=None):
    """Fail if any self-score or SCA count disagrees, retaining every sample score."""
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    summaries = []
    for language in LANGUAGES:
        reference = prepared / "references" / language
        result = score_files(
            reference / "official.jsonl",
            reference / "reference.rttm",
            reference / "self-hypothesis.jsonl",
            reference / "reference.rttm",
        )
        (destination / f"self-{language}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        metrics = result["overall"]
        check_self_scores(language, metrics)
        unavailable = known_self_score_unavailable(result["records"], read_records(reference / "official.jsonl"))
        records.extend(result["records"])
        summaries.append(
            {
                "language": language,
                "recordings": len(result["records"]),
                "metrics": metrics,
                "official_cp_unavailable": unavailable,
            }
        )
        print(json.dumps({"validated_language": language, "recordings": len(result["records"])}), flush=True)
    receipt = {
        "by_language": summaries,
        "overall": aggregate(records),
        "self_score_absolute_tolerance": SELF_SCORE_ABSOLUTE_TOLERANCE,
    }
    if leaderboard_counts:
        with leaderboard_counts.open(encoding="utf-8") as handle:
            expected_counts = {row["language"]: row for row in csv.DictReader(handle)}
        receipt["leaderboard_count_comparison"] = [
            {
                "language": row["language"],
                "actual_recordings": row["recordings"],
                "sca_minimum_compatible_count": int(expected_counts[row["language"]]["minimum_compatible_count"]),
                "equals_minimum": row["recordings"]
                == int(expected_counts[row["language"]]["minimum_compatible_count"]),
                "compatible_with_published_sca": str(row["recordings"])
                in expected_counts[row["language"]]["candidate_counts_le_1000"].split(";"),
            }
            for row in summaries
        ]
    if legacy_manifest:
        receipt["legacy_english_overlap"] = english_overlap(prepared, legacy_manifest)
    (destination / "validation-summary.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")


def main():
    """Score only references; no model, GPU, or dataset download."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--leaderboard-counts", type=Path)
    parser.add_argument("--legacy-manifest", type=Path)
    args = parser.parse_args()
    validate(args.prepared, args.output, args.leaderboard_counts, args.legacy_manifest)


if __name__ == "__main__":
    main()
