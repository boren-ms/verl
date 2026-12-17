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

"""Compile internal results and public references without running inference."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from scripts.dais2_inference.prepare import LANGUAGES

OFFICIAL_METRICS = {
    "der_forced": "DER_c0_all",
    "der_forced_c25": "DER_c25_all",
    "jer_forced": "JER",
    "sca": "SCA",
    "spk_count_mae": "MAE",
    "cpwer": "cpWER",
    "cpcer": "cpCER",
    "cpser": "cpSER",
}
FIELDS = (
    "source",
    "system",
    "repeat",
    "variant",
    "protocol",
    "language",
    "overlap_bucket",
    "metric",
    "value",
    "numerator",
    "denominator",
    "recordings",
    "rank",
    "rank_scope",
    "gain_vs_B0",
    "gain_vs_PX",
    "gain_definition",
)


def gain(baseline, candidate):
    """Use 1 - B/A; an absent or zero baseline has no defined gain."""
    return None if baseline is None or baseline == 0 else 1 - candidate / baseline


def official_rows(root, system, repeat, variant, metadata):
    """Aggregate speaker-time primitives, keeping cp units separate."""
    totals = defaultdict(lambda: [0.0, 0.0, 0])
    for language in LANGUAGES:
        result = json.loads((root / language / f"official.{variant}.json").read_text())
        expected = {key for key, row in metadata.items() if row["language"] == language}
        if {row["id"] for row in result["records"]} != expected:
            raise ValueError("official score coverage mismatch")
        for row in result["records"]:
            bucket = metadata[row["id"]]["overlap_type"].lower()
            if bucket not in {"low", "medium", "high"}:
                raise ValueError("unknown overlap bucket")
            for name, score in row["metrics"].items():
                if name not in OFFICIAL_METRICS:
                    continue
                metric = OFFICIAL_METRICS[name]
                scopes = [(language, "all"), ("overall", "all")]
                if name == "der_forced":
                    scopes.extend([(language, bucket), ("overall", bucket)])
                for scope_language, scope_bucket in scopes:
                    key = (scope_language, scope_bucket, metric)
                    numerator, denominator, count = totals[key]
                    totals[key] = [numerator + score["numerator"], denominator + score["denominator"], count + 1]
    return [
        dict(
            source="local",
            system=system,
            repeat=repeat,
            variant=variant,
            protocol="official",
            language=language,
            overlap_bucket=bucket,
            metric=metric,
            value=numerator / denominator if denominator else None,
            numerator=numerator,
            denominator=denominator,
            recordings=count,
        )
        for (language, bucket, metric), (numerator, denominator, count) in sorted(totals.items())
    ]


def protocol_rows(root, system, repeat, variant):
    """Do not combine word and character reference lengths across languages."""
    totals = defaultdict(lambda: [0.0, 0.0, 0])
    for language in LANGUAGES:
        result = json.loads((root / language / f"protocol.{variant}" / "scores.json").read_text())
        count = len(result["sessions"])
        metrics = {}
        for name, score in result["der"].items():
            aggregate = score["aggregate"]
            errors = sum(aggregate[key] for key in ("missed_speaker_time", "falarm_speaker_time", "speaker_error_time"))
            metrics["DER_" + name] = (errors, aggregate["scored_speaker_time"])
        unit = "char" if result["char_level"] else "word"
        for name, score in result["metrics"].items():
            aggregate = score["aggregate"]
            metrics[name + "_" + unit] = (aggregate["errors"], aggregate["length"])
        for metric, (numerator, denominator) in metrics.items():
            for scope in (language, "overall"):
                key = (scope, metric)
                previous = totals[key]
                totals[key] = [previous[0] + numerator, previous[1] + denominator, previous[2] + count]
    return [
        dict(
            source="local",
            system=system,
            repeat=repeat,
            variant=variant,
            protocol="_protocol",
            language=language,
            overlap_bucket="all",
            metric=metric,
            value=numerator / denominator if denominator else None,
            numerator=numerator,
            denominator=denominator,
            recordings=count,
        )
        for (language, metric), (numerator, denominator, count) in sorted(totals.items())
    ]


def leaderboard_rows(source):
    """Preserve missing public cells and label Vietnamese syllable scoring."""
    rows = []
    with source.open(newline="") as handle:
        for original in csv.DictReader(handle):
            if original["channel"] != "mono":
                continue
            for field, metric in (
                ("der", "DER_c0_all"),
                ("cpwer", "cpWER"),
                ("cpcer", "cpCER"),
                ("sca", "SCA"),
                ("mae", "MAE"),
            ):
                if not original[field]:
                    continue
                if field == "cpwer" and original["language"] == "vi":
                    metric = "cpSER"
                value = float(original[field])
                rows.append(
                    dict(
                        source="public",
                        system=original["name"],
                        repeat="public",
                        variant="raw",
                        protocol="official",
                        language=original["language"],
                        overlap_bucket=original["overlap_bucket"],
                        metric=metric,
                        value=value if metric == "MAE" else value / 100,
                    )
                )
    return rows


def scope_key(row):
    return tuple(row[key] for key in ("variant", "protocol", "language", "overlap_bucket", "metric"))


def add_means_ranks_gains(rows, require_complete=True):
    """Rank repeat means only against exactly matching public raw protocols."""
    groups = defaultdict(list)
    for row in rows:
        if row["source"] == "local":
            groups[(row["system"], scope_key(row))].append(row)
    averages = []
    for members in groups.values():
        if {row["repeat"] for row in members} != {1, 2} or len(members) != 2:
            if require_complete:
                raise ValueError("both repeats are required for every result scope")
            continue
        if any(row["value"] is None for row in members):
            continue
        if len({row["recordings"] for row in members}) != 1 or not math.isclose(
            members[0]["denominator"], members[1]["denominator"], rel_tol=1e-12, abs_tol=1e-9
        ):
            raise ValueError("repeat reference coverage differs")
        averages.append(
            {
                **members[0],
                "repeat": "mean",
                "value": mean(row["value"] for row in members),
                "numerator": mean(row["numerator"] for row in members),
            }
        )
    rows = rows + averages
    baselines = {
        (row["system"], row["repeat"], scope_key(row)): row["value"] for row in rows if row["source"] == "local"
    }
    ranks = defaultdict(list)
    for row in rows:
        if (
            row["protocol"] == "official"
            and row["variant"] == "raw"
            and row["repeat"] in {"public", "mean"}
            and row["value"] is not None
        ):
            ranks[scope_key(row)].append(row)
    for members in ranks.values():
        for row in members:
            if not any(other["source"] == "public" for other in members):
                continue
            value = row["value"]
            row["rank"] = 1 + sum(
                other["value"] > value if row["metric"] == "SCA" else other["value"] < value for other in members
            )
            row["rank_scope"] = "available public systems + local two-repeat means; matched metric only"
    for row in rows:
        if row["source"] != "local" or row["system"] == "B0" or row["value"] is None:
            continue
        if row["metric"] == "SCA":
            continue
        for baseline in ("B0", "PX"):
            if baseline == "PX" and row["system"] != "R-win":
                continue
            value = baselines.get((baseline, row["repeat"], scope_key(row)))
            row["gain_vs_" + baseline] = gain(value, row["value"])
            row["gain_definition"] = "1 - B/A"
    return rows


def main():
    """Read explicit result locations; never upload private data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="JSON list of system/repeat/scoring_root")
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--leaderboard", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = json.loads(args.runs.read_text())
    if {(run["system"], run["repeat"]) for run in runs} != {
        (system, repeat) for system in ("M0", "PX", "R-win", "B0") for repeat in (1, 2)
    } or len(runs) != 8:
        raise ValueError("exactly eight system/repeat result roots are required")
    metadata = {}
    for language in LANGUAGES:
        for line in (args.manifests / f"public-{language}.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["id"] in metadata or row["language"] != language:
                raise ValueError("duplicate or inconsistent manifest ID")
            metadata[row["id"]] = row
    rows = []
    for run in runs:
        for variant in ("raw", "P1"):
            rows.extend(official_rows(Path(run["scoring_root"]), run["system"], run["repeat"], variant, metadata))
            rows.extend(protocol_rows(Path(run["scoring_root"]), run["system"], run["repeat"], variant))
    rows = add_means_ranks_gains(rows + leaderboard_rows(args.leaderboard))
    if any(row["value"] is not None and not math.isfinite(row["value"]) for row in rows):
        raise ValueError("non-finite score")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
