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

"""Export published DAIS-2 public scores without accessing the gated dataset."""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

LANGUAGES = tuple("ar bn de en es fr hi id it ja ko mr pt ru ta te th tl tr vi zh".split())
SOURCE_URL = "https://research.withdavid.ai/blog/dais"
METRICS = ("der", "cpwer", "cpcer", "sca", "mae")


def extract_public_data(html):
    """Decode Next.js Flight strings before reading the publicData object."""
    chunks = []
    for match in re.finditer(r"self\.__next_f\.push\((.*?)\)</script>", html, re.DOTALL):
        value = json.loads(match.group(1))
        chunks.extend(part for part in value[1:] if isinstance(part, str))
    flight = "".join(chunks)
    marker = re.search(r"\"publicData\"\s*:\s*(?=\{)", flight)
    if marker is None:
        raise ValueError("page does not contain an inline publicData object")
    payload, _ = json.JSONDecoder().raw_decode(flight[marker.end() :])
    if not isinstance(payload.get("systems"), list) or not isinstance(payload.get("results"), list):
        raise ValueError("unexpected publicData schema")
    return payload


def diarization_rows(payload):
    """Keep absent bucket metrics blank instead of copying overall values."""
    systems = {row["id"]: row for row in payload["systems"]}
    grouped = {}
    for row in payload["results"]:
        metric = row["metric"]
        if row["channel"] != "mono" or metric not in (*METRICS, "der_low", "der_medium", "der_high"):
            continue
        language = row["language"]
        if language not in (*LANGUAGES, "all"):
            raise ValueError(f"unrecognized language: {language}")
        bucket = metric.removeprefix("der_") if metric.startswith("der_") else "all"
        metric = "der" if bucket != "all" else metric
        key = (row["model"], language, bucket)
        if key not in grouped:
            grouped[key] = {
                "model": row["model"],
                "name": systems[row["model"]]["name"],
                "language": language,
                "channel": "mono",
                "overlap_bucket": bucket,
                **{name: None for name in METRICS},
            }
        if grouped[key][metric] is not None:
            raise ValueError(f"duplicate metric: {key}, {metric}")
        score = row["score"]
        if isinstance(score, bool) or not isinstance(score, int | float) or not math.isfinite(score):
            raise ValueError(f"invalid published score: {key}, {metric}")
        grouped[key][metric] = score
    return [grouped[key] for key in sorted(grouped)]


def sca_denominators(payload, max_samples=1000):
    """Infer compatible counts, without claiming the smallest count is exact."""
    scores = defaultdict(list)
    for row in payload["results"]:
        if row["channel"] == "mono" and row["metric"] == "sca" and row["language"] in LANGUAGES:
            scores[row["language"]].append(row["score"])
    result = []
    for language in LANGUAGES:
        informative = [value / 100 for value in scores[language] if 0 < value < 100]
        candidates = [
            count
            for count in range(1, max_samples + 1)
            if informative and all(abs(value * count - round(value * count)) < 1e-6 for value in informative)
        ]
        result.append(
            {
                "language": language,
                "sca_rows": len(scores[language]),
                "informative_rows": len(informative),
                "minimum_compatible_count": candidates[0] if candidates else None,
                "candidate_counts_le_1000": ";".join(map(str, candidates)),
                "inference": "compatible_denominators_not_verified_sample_counts",
            }
        )
    return result


def write_csv(destination, rows, fields):
    """Write stable UTF-8 CSV without rounding published scores."""
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export(html_path, output):
    """Save the source payload, full scores, diarization subset, and receipt."""
    raw = html_path.read_bytes()
    payload = extract_public_data(raw.decode("utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    (output / "public_data.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    write_csv(output / "public_results.csv", payload["results"], ("model", "metric", "channel", "language", "score"))
    rows = diarization_rows(payload)
    fields = ("model", "name", "language", "channel", "overlap_bucket", *METRICS)
    write_csv(output / "public_diarization.csv", [row for row in rows if row["language"] != "all"], fields)
    write_csv(output / "public_overall.csv", [row for row in rows if row["language"] == "all"], fields)
    denominators = sca_denominators(payload)
    write_csv(output / "sca_count_inference.csv", denominators, tuple(denominators[0]))
    receipt = {
        "source_url": SOURCE_URL,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "source_bytes": len(raw),
        "extracted_at_pst": datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "systems": len(payload["systems"]),
        "public_results": len(payload["results"]),
        "languages": list(LANGUAGES),
        "units": {"der": "percent", "cpwer": "percent", "cpcer": "percent", "sca": "percent", "mae": "speakers"},
        "missing_values": "not published; only DER has overlap-bucket scores in publicData",
        "initialData_used": False,
    }
    (output / "leaderboard_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    return receipt


def main():
    """Read a saved public webpage; never download audio or use HF credentials."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.html, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
