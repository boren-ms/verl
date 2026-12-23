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
"""Compare a complete ShortAudio candidate with the saved, measured S3A baseline."""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    state = json.loads(args.state.read_text())
    baseline = json.loads(args.baseline.read_text())
    candidate = json.loads(args.candidate.read_text()) if args.candidate else None
    assert baseline["submission_id"] == "short-audio-s3a-20261208"
    assert baseline["all_uuid_coverage_verified"] and len(baseline["datasets"]) == 12
    if candidate is not None:
        assert candidate["submission_id"] == state["submission_id"]
        assert candidate["model"].rstrip("/") == state["model_uri"].rstrip("/")
        assert candidate["all_uuid_coverage_verified"] and len(candidate["datasets"]) == 12
    targets = {r["dataset"]: r for r in candidate["datasets"]} if candidate else {}
    if candidate is not None:
        assert set(targets) == {r["dataset"] for r in baseline["datasets"]}
    rows = []
    for original in baseline["datasets"]:
        target = targets.get(original["dataset"])
        assert original["display_wer_status"] == "Verified"
        row = dict(locale=original["locale"], dataset=original["dataset"], recordings=original["recordings"])
        if target is not None:
            assert (target["locale"], target["recordings"]) == (row["locale"], row["recordings"])
            assert target["display_wer_status"] == "Verified"
            assert target["display_wer_reference_units"] == original["display_wer_reference_units"]
        for metric in ("display_wer_percent", "native_dter_percent"):
            source = original[metric]
            value = target[metric] if target else None
            row.update({"baseline_" + metric: source, "candidate_" + metric: value})
            row[metric + "_delta_pp"] = value - source if value is not None else None
            row[metric + "_rer_percent"] = 100 * (1 - value / source) if value is not None and source else None
        for key in ("display_wer_edits", "display_wer_reference_units", "dter_errors", "dter_units"):
            row["baseline_" + key] = original[key]
            row["candidate_" + key] = target[key] if target else None
        rows.append(row)
    assert sum(r["recordings"] for r in rows) == 11798
    means = {
        k: sum(r[k] for r in rows) / 12 if all(r[k] is not None for r in rows) else None
        for k in rows[0]
        if k not in ("locale", "dataset", "recordings")
        and not k.endswith(("_edits", "_reference_units", "_errors", "_units"))
    }
    if candidate is not None:
        for key in means:
            if key.endswith("_rer_percent"):
                defined = [row[key] for row in rows if row[key] is not None]
                means[key] = sum(defined) / len(defined) if defined else None
    args.output.mkdir(parents=True, exist_ok=True)
    receipt = dict(
        baseline_summary=str(args.baseline.resolve()),
        baseline_summary_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
        candidate_summary=str(args.candidate.resolve()) if args.candidate else None,
        candidate_summary_sha256=hashlib.sha256(args.candidate.read_bytes()).hexdigest() if args.candidate else None,
        baseline_model=baseline["model"],
        candidate_model=state["model_uri"],
        candidate_submission=state["submission_id"],
        context_enabled=False,
        baseline_details_sha256=baseline["source_details_sha256"],
        candidate_details_sha256=candidate["source_details_sha256"] if candidate else None,
        baseline_reference_protocol=baseline.get("reference_protocol", baseline.get("limitations")),
        candidate_reference_protocol=candidate.get("reference_protocol", candidate.get("limitations"))
        if candidate
        else None,
        dataset_artifacts=[
            {
                "dataset": r["dataset"],
                "baseline": {k: v for k, v in r.items() if "sha256" in k or "coverage_verified" in k},
                "candidate": {
                    k: v for k, v in targets.get(r["dataset"], {}).items() if "sha256" in k or "coverage_verified" in k
                },
            }
            for r in baseline["datasets"]
        ],
        phase=state["phase"],
        rows=rows,
        equal_dataset_means=means,
        aggregation=(
            "Equal mean of 12 dataset rates; RER average is mean of defined dataset RERs. "
            "Zero baseline gives undefined RER."
        ),
        note=(
            "Measured S3A baseline, not the user historical score column. WER and DTER are separate. "
            "MoE references include authorized ja/ko Display text."
        ),
    )
    (args.output / "comparison.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    wb = Workbook()
    sheet = wb.active
    sheet.title = "12 datasets"
    headers = list(rows[0])
    sheet.append(headers)
    for row in rows:
        sheet.append(
            [
                row[k] if row[k] is not None else ("N/A" if candidate and k.endswith("_rer_percent") else "Pending")
                for k in headers
            ]
        )
    sheet.append(
        ["Average", "Equal mean of 12", 11798]
        + [(means[k] if means[k] is not None else "Pending") if k in means else "N/A" for k in headers[3:]]
    )
    for cell in sheet[1]:
        cell.fill = PatternFill("solid", fgColor="21324A")
        cell.font = Font(color="FFFFFF", bold=True)
    for column in sheet.columns:
        sheet.column_dimensions[column[0].column_letter].width = 28
    sheet.column_dimensions["B"].width = 72
    sheet.freeze_panes = "D2"
    for line in sheet.iter_rows(min_row=2, min_col=4):
        for cell in line:
            cell.number_format = "0.00"
    provenance = wb.create_sheet("Provenance")
    for key, value in receipt.items():
        if key not in ("rows", "equal_dataset_means"):
            provenance.append([key, json.dumps(value, ensure_ascii=False) if isinstance(value, dict | list) else value])
    wb.save(args.output / "comparison.xlsx")
    stamp = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M %Z")
    with PdfPages(args.output / "comparison.pdf") as pdf:
        for metric, label in (("display_wer_percent", "Display WER"), ("native_dter_percent", "Native DTER")):

            def formatted(value):
                return f"{value:.2f}" if value is not None else "Pending"

            cells = []
            for i, row in enumerate(rows, 1):
                name = "en-US silence" if row["dataset"].endswith("longtail_sil") else row["locale"]
                cells.append(
                    [
                        str(i),
                        name,
                        str(row["recordings"]),
                        formatted(row["baseline_" + metric]),
                        formatted(row["candidate_" + metric]),
                        formatted(row[metric + "_delta_pp"]),
                    ]
                )
            cells.append(
                [
                    "",
                    "Average (12)",
                    "11798",
                    formatted(means["baseline_" + metric]),
                    formatted(means["candidate_" + metric]),
                    formatted(means[metric + "_delta_pp"]),
                ]
            )
            fig, ax = plt.subplots(figsize=(11.7, 8.3))
            ax.axis("off")
            table = ax.table(
                cellText=cells,
                colLabels=["#", "Dataset", "N", "2611S3A H0 (%)", "V4 3291 H0 (%)", "Delta (pp)"],
                loc="center",
                cellLoc="center",
                colWidths=[0.05, 0.23, 0.1, 0.23, 0.23, 0.16],
            )
            table.auto_set_font_size(False)
            table.set_fontsize(11)
            table.scale(1, 2.0)
            for (i, j), cell in table.get_celld().items():
                cell.set_edgecolor("white")
                cell.set_facecolor("#21324A" if i == 0 else ("#F0F4FA" if i % 2 else "#FFFFFF"))
                if i == 0:
                    cell.get_text().set_color("white")
                    cell.get_text().set_weight("bold")
            fig.suptitle(f"ShortAudio · {label} · S3A vs V4 without context", fontsize=16, y=0.96)
            fig.text(0.5, 0.88, f"12 datasets · 11,798 recordings · {state['phase']}", ha="center", fontsize=11)
            fig.text(
                0.5,
                0.07,
                "Same MoE references and scorer. Equal dataset means; lower is better.\n"
                "Measured S3A baseline; historical scores excluded.",
                ha="center",
                fontsize=10,
            )
            fig.text(0.98, 0.02, stamp, ha="right", fontsize=9)
            fig.tight_layout(rect=(0.03, 0.1, 0.97, 0.87))
            fig.savefig(
                args.output / ("wer.png" if metric == "display_wer_percent" else "dter.png"),
                dpi=160,
                bbox_inches="tight",
            )
            pdf.savefig(fig)
            plt.close(fig)
    print(json.dumps(dict(output=str(args.output), candidate_complete=candidate is not None, datasets=12)))


if __name__ == "__main__":
    main()
