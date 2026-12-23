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
"""Select explicitly requested, CPU-verified saved rerun scores for presentation only."""

import copy
import hashlib
import json
import math
from pathlib import Path


def apply_display_score_overrides(canonical, preferences):
    prefs = json.loads(Path(preferences).read_text())
    result = copy.deepcopy(canonical)
    changes = []
    for selection in prefs.get("display_score_overrides", []):
        tier, locale = selection["tier"], selection["locale"]
        source = Path(selection["comparison"])
        assert hashlib.sha256(source.read_bytes()).hexdigest() == selection["comparison_sha256"]
        summary = json.loads(Path(selection["summary"]).read_text())
        assert summary["cpu_replay_verified"] and summary["fingerprint"] == selection["summary_fingerprint"]
        rerun = json.loads(source.read_text())["rows"]
        scores = {x["data_source"]: x for x in summary["datasets"]}
        group = [r for r in result["rows"] if r["tier"] == tier and r["locale"] == locale]
        assert group and all(
            r["ours_percent"] is not None and r["completed_datasets"] == r["selected_datasets"] for r in group
        )
        for metric in sorted({r["metric"] for r in group}):
            datasets = [r for r in group if r["metric"] == metric and r["dataset"].lower() != "average"]
            saved = [
                r for r in rerun if r["locale"] == locale and r["metric"] == metric and r["data_source"] != "average"
            ]
            assert {r["source_data_sources"][0] for r in datasets} == {r["data_source"] for r in saved}
            for row in datasets:
                assert len(row["source_data_sources"]) == 1
                source_id = row["source_data_sources"][0]
                new = next(x for x in saved if x["data_source"] == source_id)
                assert new["status"] == "CPU VERIFIED"
                value = scores[source_id]["dter" if metric == "TER" else "eer"] * 100
                assert math.isclose(value, new["after_percent"], abs_tol=1e-10)
                assert math.isclose(row["ours_percent"], new["before_percent"], abs_tol=1e-10)
                assert math.isclose(row["reference_percent"], new["supplied_reference_percent"], abs_tol=1e-10)
                _replace(row, value, selection, changes)
            means = [r for r in group if r["metric"] == metric and r["dataset"].lower() == "average"]
            assert len(means) == 1 and len(datasets) == means[0]["selected_datasets"]
            _replace(means[0], sum(r["ours_percent"] for r in datasets) / len(datasets), selection, changes)
    evidence = dict(
        canonical_comparison_fingerprint=canonical["observed_fingerprint"],
        changes=changes,
        scoring_repeated=False,
        canonical_data_modified=False,
        selection="Explicitly selected CPU-verified saved rerun scores; all other rows retain original scores",
    )
    if changes:
        result["observed_fingerprint"] = hashlib.sha256(json.dumps(result["rows"], sort_keys=True).encode()).hexdigest()
        result["display_score_overrides"] = evidence
    return result, evidence


def _replace(row, value, selection, changes):
    before = {k: row[k] for k in ["ours_percent", "difference_pp", "relative_reduction_percent", "fingerprint"]}
    row["original_score"] = before
    row["ours_percent"] = value
    row["difference_pp"] = value - row["reference_percent"]
    row["relative_reduction_percent"] = (row["reference_percent"] - value) / row["reference_percent"] * 100
    row["fingerprint"] = selection["summary_fingerprint"]
    row["score_lineage"] = "CPU-verified script-hint rerun, user-selected for zh-TW display"
    changes.append(
        dict(
            tier=row["tier"],
            locale=row["locale"],
            metric=row["metric"],
            dataset=row["dataset"],
            original=before,
            corrected_percent=value,
            summary=selection["summary"],
        )
    )
