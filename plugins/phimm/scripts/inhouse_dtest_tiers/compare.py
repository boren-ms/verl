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
"""Write reference comparisons; incomplete suites never produce average scores."""

import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def verify_score_sources(summary, state):
    gaps = []
    case = state["cases"][summary["case"]]
    for path, digest in summary["source_sha256"].items():
        source = Path(path)
        if source.exists():
            if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Audited score source changed: {path}")
            continue
        # A separately preserved terminal proof can establish lifecycle after a
        # metadata snapshot is lost. It cannot replace hypotheses or count audits.
        alternative = case.get("missing_native_snapshot_alternative", {})
        if path != case.get("native_evidence") or alternative.get("missing_sha256") != digest:
            raise FileNotFoundError(path)
        raw = Path(alternative["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != alternative["sha256"]:
            raise ValueError("Preserved native terminal proof changed")
        terminal = json.loads(raw)
        if terminal["submission_id"] != case["submission_id"] or terminal["status"] != "SUCCEEDED":
            raise ValueError("Preserved terminal proof does not match the completed submission")
        gaps.append(dict(missing_path=path, **alternative, original_snapshot_hash_verified=False))
    return gaps


def comparison_rows(catalog, summaries):
    output = []
    for reference in catalog["references"]:
        tier, locale, metric = reference["Tier"], reference["Locale"], reference["metric"]
        selected = [
            d for d in catalog["datasets"] if d["tier"] == tier and d["locale"] == locale and metric in d["metrics"]
        ]
        average = reference["Dataset"].lower() == "average"
        if not average:
            selected = [d for d in selected if d["reference_labels"][metric] == reference["Dataset"]]
            if len(selected) != 1:
                raise ValueError(f"Reference membership not unique: {reference}")
        summary = summaries.get(tier.lower(), {})
        if not summary.get("cpu_replay_verified"):
            summary = {}
        audited = {d["data_source"]: d for d in summary.get("datasets", [])}
        key = "dter" if metric == "ter" else "eer"
        measured = [audited.get(d["data_source"], {}).get(key) for d in selected]
        complete = bool(selected) and all(v is not None for v in measured)
        ours = 100 * sum(measured) / len(measured) if complete else None
        ref = reference["percent"]
        output.append(
            dict(
                tier=tier,
                locale=locale,
                metric=metric.upper(),
                dataset=reference["Dataset"],
                reference_percent=ref,
                ours_percent=ours,
                difference_pp=ours - ref if ours is not None else None,
                relative_reduction_percent=(ref - ours) / ref * 100 if ours is not None and ref else None,
                completed_datasets=sum(v is not None for v in measured),
                selected_datasets=len(selected),
                aggregation="equal_dataset_mean" if average else "summed_parent_counts_within_dataset",
                reference_rounded_dataset_mean=sum(d["reference_percent"][metric] for d in selected) / len(selected),
                source_data_sources=[d["data_source"] for d in selected],
                source_manifests=[d["manifest"] for d in selected],
                fingerprint=summary.get("fingerprint"),
            )
        )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    root = args.run_root
    out = args.output or root / "report"
    out.mkdir(exist_ok=True, parents=True)
    state = json.loads((root / "state.json").read_text())
    catalog_raw = (HERE / "catalog.json").read_bytes()
    catalog = json.loads(catalog_raw)
    summaries = {p.stem: json.loads(p.read_text()) for p in (root / "summaries").glob("tier*.json")}
    native_snapshot_gaps = []
    for summary in summaries.values():
        if isinstance(summary, dict) and summary.get("cpu_replay_verified"):
            native_snapshot_gaps.extend(verify_score_sources(summary, state))
    rows = comparison_rows(catalog, summaries)
    data = dict(
        actual_processing_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        catalog_sha256=hashlib.sha256(catalog_raw).hexdigest(),
        reference_source_sha256=catalog["source_sha256"],
        model=catalog["model"],
        aggregation="All averages: equal dataset means within exact Tier/locale/suite",
        reference_limitations=state["reference_limitations"],
        native_snapshot_gaps=native_snapshot_gaps,
        rows=rows,
    )
    fingerprint = hashlib.sha256(json.dumps(data["rows"], sort_keys=True).encode()).hexdigest()
    data["observed_fingerprint"] = fingerprint
    (out / "comparison_raw.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    columns = [
        "tier",
        "locale",
        "dataset",
        "reference_percent",
        "ours_percent",
        "difference_pp",
        "relative_reduction_percent",
        "completed_datasets",
        "selected_datasets",
    ]
    workbook = Workbook()
    workbook.remove(workbook.active)
    for tier in range(1, 5):
        for metric in ("TER", "EER"):
            selected = [r for r in rows if r["tier"] == f"Tier{tier}" and r["metric"] == metric]
            worksheet = workbook.create_sheet(f"Tier{tier}_{metric}")
            worksheet.append(columns)
            for row in selected:
                worksheet.append([row[c] for c in columns])
                if row["dataset"].lower() == "average":
                    for cell in worksheet[worksheet.max_row]:
                        cell.fill = PatternFill("solid", fgColor="E2F0D9")
                        cell.font = Font(bold=True)
            for cell in worksheet[1]:
                cell.fill = PatternFill("solid", fgColor="193F60")
                cell.font = Font(color="FFFFFF", bold=True)
            for col in ("D", "E", "F", "G"):
                for cell in worksheet[col][1:]:
                    cell.number_format = "0.00"
                worksheet.column_dimensions[col].width = 23
            worksheet.column_dimensions["A"].width = 9
            worksheet.column_dimensions["B"].width = 15
            worksheet.column_dimensions["C"].width = 95
            worksheet.freeze_panes = "D2"
            worksheet.auto_filter.ref = worksheet.dimensions
            for cells in worksheet:
                for cell in cells:
                    cell.alignment = Alignment(vertical="center")
            with (out / f"tier{tier}_{metric.lower()}.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows({k: r[k] for k in columns} for r in selected)
            averages = [r for r in selected if r["dataset"].lower() == "average"]
            for start in range(0, len(averages), 26):
                group = averages[start : start + 26]
                labels = ["Locale", "Reference (%)", "Our decode (%)", "Delta (pp)", "Rel. reduction (%)", "Datasets"]
                table_rows = []
                for r in group:
                    nums = [
                        f"{r[k]:.2f}" if r[k] is not None else "Pending"
                        for k in ("reference_percent", "ours_percent", "difference_pp", "relative_reduction_percent")
                    ]
                    table_rows.append([r["locale"], *nums, f"{r['completed_datasets']}/{r['selected_datasets']}"])
                fig, ax = plt.subplots(figsize=(12, 1.3 + 0.32 * len(group)))
                ax.axis("off")
                ax.set_title(f"Tier{tier} {metric} | Step40 v2 reference vs our Display decode", fontsize=14, pad=12)
                table = ax.table(cellText=table_rows, colLabels=labels, loc="center", cellLoc="center")
                table.auto_set_font_size(False)
                table.set_fontsize(10)
                table.scale(1, 1.5)
                for (i, _), cell in table.get_celld().items():
                    cell.set_edgecolor("#D0DCE8")
                    if i == 0:
                        cell.set_facecolor("#193F60")
                        cell.set_text_props(color="white", weight="bold")
                fig.text(
                    0.5,
                    0.015,
                    "Equal dataset means per locale/suite; lower is better. Positive relative reduction is better.",
                    ha="center",
                    fontsize=9,
                )
                fig.tight_layout(rect=(0, 0.04, 1, 1))
                fig.savefig(
                    out / f"tier{tier}_{metric.lower()}_averages_{start // 26 + 1}.png", dpi=160, bbox_inches="tight"
                )
                plt.close(fig)
    workbook.save(out / "reference_comparison.xlsx")
    inventory_path = root / "prepared/inventory.json"
    inventory_raw = inventory_path.read_bytes() if inventory_path.exists() else None
    inventory = json.loads(inventory_raw) if inventory_raw is not None else {"datasets": []}
    prepared = {r["data_source"] for r in inventory["datasets"] if r["status"] == "PUBLISHED_VERIFIED"}
    body = []
    for key, case in state["cases"].items():
        native_phase = case.get("native_ray_status") or {"WAITING_NATIVE_ADMISSION": "Pending admission"}.get(
            case.get("phase"), case.get("phase", "Pending")
        )
        if case.get("native_ray_status") == "SUCCEEDED" and not case.get("cpu_replay_verified"):
            native_phase = "SUCCEEDED; audit pending"
        if case.get("targeted_recovery_state"):
            recovery = json.loads(Path(case["targeted_recovery_state"]).read_text())["cases"]["tier1_recovery"]
            phase = {
                "WAITING_NATIVE_ADMISSION": "pending admission",
                "WAITING_RAY_API_STARTUP": "Ray startup",
            }.get(recovery["phase"], recovery["phase"].replace("_", " ").lower())
            native_phase = f"1-parent recovery: {phase}; full audit pending"
        if case.get("pool_reuse_state"):
            rerun = json.loads(Path(case["pool_reuse_state"]).read_text())["cases"]["script_hint"]
            native_phase = "Original verified; script-hint rerun: " + {
                "WAITING_NATIVE_ADMISSION": "pending admission"
            }.get(rerun["phase"], rerun["phase"].replace("_", " ").lower())
        if case.get("native_ray_status") and case.get("native_pool_suspended"):
            native_phase += "; paused"
        body.append(
            [
                key.title(),
                "2 x 8",
                f"{len(prepared.intersection(case['datasets']))}/{case['dataset_count']}",
                str(case["ter_count"]),
                str(case["eer_count"]),
                native_phase,
            ]
        )
    fig, ax = plt.subplots(figsize=(13, 3.2))
    ax.axis("off")
    ax.set_title("Four-tier Step40 v2 evaluation | Reference comparison status", fontsize=14)
    table = ax.table(
        cellText=body,
        colLabels=["Tier", "GPU topology", "Manifests ready", "TER datasets", "EER datasets", "Native phase"],
        loc="center",
        cellLoc="center",
        colWidths=[0.08, 0.1, 0.13, 0.12, 0.12, 0.45],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.8)
    for (i, _), cell in table.get_celld().items():
        cell.set_edgecolor("#D0DCE8")
        if i == 0:
            cell.set_facecolor("#193F60")
            cell.set_text_props(color="white", weight="bold")
    fig.text(
        0.5,
        0.015,
        "No score/average is complete until exact Ray success, reference/count audits and fixed-scorer replay pass.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "status_tiers.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    status = dict(
        actual_processing_utc=data["actual_processing_utc"],
        scheduled_delivery_utc=state.get("scheduled_delivery_utc"),
        catalog_sha256=data["catalog_sha256"],
        inventory_sha256=hashlib.sha256(inventory_raw).hexdigest() if inventory_raw is not None else None,
        rows=body,
        native_observed_utc={k: c.get("native_observed_utc") for k, c in state["cases"].items()},
        preparation_pipeline=state.get("preparation_pipeline"),
        score_comparison_fingerprint=fingerprint,
        figure_sha256=hashlib.sha256((out / "status_tiers.png").read_bytes()).hexdigest(),
    )
    (out / "status_raw.json").write_text(json.dumps(status, indent=2) + "\n")
    print(
        json.dumps(
            {
                "observed_fingerprint": fingerprint,
                "output": str(out),
                "complete_rows": sum(r["ours_percent"] is not None for r in rows),
                "rows": len(rows),
            }
        )
    )


if __name__ == "__main__":
    main()
