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
"""Pin selected inhouse Tiers locally; never prepare data, score or mutate resources."""

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

TIERS = [f"Tier{i}" for i in range(1, 5)]


def select_tiers(values):
    tokens = [part.strip().lower() for value in values for part in value.split(",") if part.strip()]
    if not tokens:
        raise ValueError("Select at least one Tier")
    if any(token in ("all", "full") for token in tokens):
        if len(tokens) != 1:
            raise ValueError("Use all/full alone, or list explicit Tiers")
        return TIERS.copy()
    selected = set()
    for token in tokens:
        match = re.fullmatch(r"(?:tier\s*|t)?([1-4])", token)
        if match is None:
            raise ValueError(f"Unknown Tier: {token}; expected T1..T4 or all")
        selected.add(f"Tier{match[1]}")
    return [tier for tier in TIERS if tier in selected]


def create_plan(catalog_path, values, mode, model, output):
    tiers = select_tiers(values)
    if mode == "evaluate" and not (model and model.strip()):
        raise ValueError("Evaluation requires an explicit --model; catalog.model is historical metadata")
    raw = catalog_path.read_bytes()
    catalog = json.loads(raw)
    datasets = [row for row in catalog["datasets"] if row["tier"] in tiers]
    references = [row for row in catalog["references"] if row["Tier"] in tiers]
    keys = [(row["tier"], row["data_source"]) for row in datasets]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate Tier/data_source in catalog")
    coverage = {}
    for tier in tiers:
        members = [row for row in datasets if row["tier"] == tier]
        if not members:
            raise ValueError(f"No datasets for {tier}")
        if any(not row["metrics"] or set(row["metrics"]) - {"ter", "eer"} for row in members):
            raise ValueError(f"Invalid metric membership for {tier}")
        coverage[tier] = {"union_datasets": len(members)}
        for metric in ("ter", "eer"):
            suite = [row for row in members if metric in row["metrics"]]
            coverage[tier][f"{metric}_datasets"] = len(suite)
            expected = {(row["locale"], row["reference_labels"][metric]) for row in suite}
            ref_rows = [row for row in references if row["Tier"] == tier and row["metric"] == metric]
            actual = [(row["Locale"], row["Dataset"]) for row in ref_rows if row["Dataset"].lower() != "average"]
            averages = [row["Locale"] for row in ref_rows if row["Dataset"].lower() == "average"]
            if len(actual) != len(expected) or set(actual) != expected:
                raise ValueError(f"Reference dataset membership mismatch: {tier}/{metric}")
            locales = {row["locale"] for row in suite}
            if len(averages) != len(locales) or set(averages) != locales:
                raise ValueError(f"Missing or duplicate reference locale average: {tier}/{metric}")
            coverage[tier][f"{metric}_locales"] = len(locales)
    selected = {**catalog, "datasets": datasets, "references": references}
    digest = hashlib.sha256(raw).hexdigest()
    selected["selection"] = {"tiers": tiers, "source_catalog_sha256": digest}
    plan = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "tiers": tiers,
        "target_model": model,
        "catalog_model_metadata": catalog.get("model"),
        "source_catalog": str(catalog_path.resolve()),
        "source_catalog_sha256": digest,
        "coverage": coverage,
        "total_union_datasets": len(datasets),
        "target_model_binding_required": True,
        "execution_authorized_by_plan": False,
        "resource_or_submission_identities_inherited": False,
        "next_stage": "Bind run-owned inputs and verify effective configs; this is not a launch request",
    }
    preferences = {
        "baseline_label": "Reference",
        "repro_label": "Repro",
        "display_columns": ["locale", "relative_reduction_percent"],
        "display_groups": [tier.replace("Tier", "T") for tier in tiers],
        "display_score_overrides": [],
        "show_error_rate_values": False,
        "show_difference_pp": False,
        "include_overall_locale_average": True,
        "overall_locale_average_method": "arithmetic mean of unrounded locale RER values",
    }
    documents = {
        "plan.json": plan,
        "catalog.selected.json": selected,
        "groups.json": {tier.replace("Tier", "T"): {"tier": tier} for tier in tiers},
        "presentation_preferences.json": preferences,
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, value in documents.items():
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--tiers", nargs="+", default=["all"])
    parser.add_argument("--mode", choices=("evaluate", "report", "status", "rescore"), default="evaluate")
    parser.add_argument("--model", help="Exact target checkpoint identity; required for a new evaluation")
    parser.add_argument("--output", type=Path, required=True, help="New local planning directory")
    args = parser.parse_args()
    try:
        plan = create_plan(args.catalog, args.tiers, args.mode, args.model, args.output)
    except (ValueError, KeyError, FileExistsError) as error:
        parser.error(str(error))
    print(json.dumps({key: plan[key] for key in ("mode", "tiers", "coverage", "total_union_datasets")}, indent=2))


if __name__ == "__main__":
    main()
