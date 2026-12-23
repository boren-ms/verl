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
"""Render the exact 12-dataset comparison from verified replay, or Pending rows."""

import argparse
import csv
import datetime
import hashlib
import json
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
HEADERS = [
    "Locale",
    "Dataset",
    "N",
    "Reference %",
    "Display WER %",
    "MoE TER %",
    "Native DTER %",
    "WER delta pp",
]
KEYS = [
    "locale",
    "dataset",
    "recordings",
    "reference_percent",
    "display_wer_percent",
    "moe_ter_percent",
    "native_dter_percent",
    "display_wer_delta_pp",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, help="Verified replay/summary.json; omit for Pending report")
    parser.add_argument("--ter-summary", type=Path, help="Verified ter_replay/summary.json; both MoE CLI modes")
    parser.add_argument("--protocol-audit", type=Path, help="MoE CLI and online TxFlow reference provenance audit")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import fitz
    import matplotlib
    import openpyxl

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from openpyxl.styles import Alignment, Font, PatternFill

    catalog = json.loads((HERE / "catalog.json").read_text())
    summary = json.loads(args.summary.read_text()) if args.summary else None
    ter_summary = json.loads(args.ter_summary.read_text()) if args.ter_summary else None
    ter_results = {}
    if ter_summary:
        assert summary is not None
        assert ter_summary["submission_id"] == summary["submission_id"]
        assert ter_summary["model"] == catalog["model"] and ter_summary["all_uuid_coverage_verified"]
        assert ter_summary["recordings"] == 11798
        ter_results = {r["dataset"]: r for r in ter_summary["datasets"]}
        assert len(ter_results) == 12 and set(ter_results) == {e["Dataset"] for e in catalog["datasets"]}
    if summary:
        assert summary["submission_id"] == "short-audio-s3a-20261208"
        assert summary["model"] == catalog["model"] and summary["all_uuid_coverage_verified"]
        results = {r["dataset"]: r for r in summary["datasets"]}
        assert len(results) == 12 and set(results) == {e["Dataset"] for e in catalog["datasets"]}
    else:
        results = {}
    args.output.mkdir(parents=True, exist_ok=True)
    data = args.output / "data"
    figures = args.output / "figures"
    data.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    rows = []
    for entry in catalog["datasets"]:
        result = results.get(entry["Dataset"])
        row = dict(
            locale=entry["Locale"],
            dataset=entry["Dataset"],
            recordings=entry["recordings"],
            reference_percent=float(entry["2611s3a"]),
            display_wer_percent=None,
            moe_ter_percent=None,
            native_dter_percent=None,
            display_wer_delta_pp=None,
        )
        if result:
            assert result["recordings"] == entry["recordings"]
            assert result["manifest_sha256"] == entry["manifest_sha256"]
            assert result["reference_percent"] == row["reference_percent"]
            row.update({key: result[key] for key in KEYS[4:] if key in result})
        if entry["Dataset"] in ter_results:
            ter = ter_results[entry["Dataset"]]
            assert ter["manifest_sha256"] == entry["manifest_sha256"] and ter["recordings"] == entry["recordings"]
            assert ter["native_dter_exact_match"]
            assert abs(ter["dter"]["percent"] - row["native_dter_percent"]) < 1e-10
            row["moe_ter_percent"] = ter["ter"]["percent"]
        rows.append(row)
    assert len(rows) == 12 and sum(r["recordings"] for r in rows) == 11798
    mean = dict(locale="Mean", dataset="Equal weight: all 12 datasets", recordings=11798)
    for key in KEYS[3:]:
        mean[key] = sum(r[key] for r in rows) / 12 if all(r[key] is not None for r in rows) else None
    canonical = rows + [mean]
    (data / "comparison.json").write_text(json.dumps(canonical, ensure_ascii=False, indent=2) + "\n")
    with (data / "comparison.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=KEYS, delimiter="\t")
        writer.writeheader()
        writer.writerows(canonical)
    limitations = [
        "Independent corpus SpeechInsight Display WER and native DTER are different metrics.",
        "Historical scorer/decoding receipts are unavailable; deltas are descriptive only.",
        "MoE online SI can use official TxFlow refs instead of local manifests; "
        "the historical snapshot is unavailable.",
        "MoE TER = nondisfluency; DTER = disfluencytolerant. "
        "Both score DisplayTranscription, including case/punctuation.",
        "Only the supplied 2611-stage2-v2 (2611s3a) column is compared; 12-set reference mean 8.6616667%.",
        (
            "All 11,798 UUIDs retained; ja/ko use historical MoE ShortAudio TSV refs by user authorization. "
            "Original lexical fields stay empty; only current S3A predictions are scored."
            if summary and summary.get("reference_protocol")
            else "All 11,798 UUIDs retained; Japanese/Korean missing lexical refs keep Display WER Pending."
        ),
        "Standalone step-40 evaluation; no training curves or reward-core training diagnostics.",
    ]
    if summary:
        limitations.extend(summary.get("limitations", []) if summary.get("reference_protocol") else [])
        limitations.extend(
            r["dataset"] + ": " + r["pending_reason"] for r in summary["datasets"] if r.get("pending_reason")
        )
    if ter_summary:
        matches = [sum(r[f"{mode}_matches_reference_2dp"] for r in ter_results.values()) for mode in ("ter", "dter")]
        limitations.append(
            f"Historical score matches at 2 decimals: TER {matches[0]}/12, DTER {matches[1]}/12; metric unconfirmed."
        )
    match_caption = (
        f"Numeric ref matches (2dp): TER {matches[0]}/12, DTER {matches[1]}/12. "
        if ter_summary
        else "TER/DTER ref metric unknown. "
    )
    wer_scored = [r for r in rows if r["display_wer_percent"] is not None]
    wer_matches = sum(f"{r['display_wer_percent']:.2f}" == f"{r['reference_percent']:.2f}" for r in wer_scored)
    match_caption = f"WER matches {wer_matches}/{len(wer_scored)}; " + match_caption
    complete = summary is not None and all(r["display_wer_percent"] is not None for r in rows)
    effective = [
        ["Model", "2611S3A (user label)", "2611S3A step 40 qwen_hf"],
        ["Scorer", "Unknown: no original receipt", "SI 2.28.4 Display WER; TER 2.22.1 nondisfluency / DTER"],
        ["Decoding", "Unknown: no original receipt", "Greedy, temperature 0, n=1; no history"],
        ["Data/prompt", "Named ShortAudio datasets", "Exact 12; full audio; Display; known locale/language"],
    ]
    evidence = dict(
        collected_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        status="Verified" if complete else "Partial / Pending" if summary else "Pending",
        catalog=catalog,
        replay=summary,
        ter_replay=ter_summary,
        protocol_audit=json.loads(args.protocol_audit.read_text()) if args.protocol_audit else None,
        rows=canonical,
        effective_settings=effective,
        limitations=limitations,
        submission_id="short-audio-s3a-20261208",
        missing_reasons={r["dataset"]: r["pending_reason"] for r in summary["datasets"] if r.get("pending_reason")}
        if summary
        else {"measured_metrics": "Evaluation/replay not yet verified"},
        source_summary_sha256=hashlib.sha256(args.summary.read_bytes()).hexdigest() if summary else None,
        ter_summary_sha256=hashlib.sha256(args.ter_summary.read_bytes()).hexdigest() if ter_summary else None,
        protocol_audit_sha256=hashlib.sha256(args.protocol_audit.read_bytes()).hexdigest()
        if args.protocol_audit
        else None,
        report_generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        comparison_scope=dict(
            reference_column="2611-stage2-v2 (2611s3a)",
            reference_key="2611s3a",
            targets=["Independent Display WER", "Independent MoE TER", "Native and independent DTER"],
            reference_metric_confirmed=False,
        ),
        display_wer_numeric_matches_2dp=wer_matches,
        display_wer_scored_datasets=len(wer_scored),
    )
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "ShortAudio 12"
    sheet.append(HEADERS)
    for row in canonical:
        sheet.append([row[k] if row[k] is not None else "Pending" for k in KEYS])
    sheet.freeze_panes = "C2"
    sheet.auto_filter.ref = "A1:H13"
    for cell in sheet[1]:
        cell.font = Font(color="FFFFFF", bold=True)
        cell.fill = PatternFill("solid", fgColor="173A5E")
    for i, width in enumerate([12, 86, 10, 17, 20, 20, 20, 18], 1):
        sheet.column_dimensions[openpyxl.utils.get_column_letter(i)].width = width
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            if cell.column >= 4 and isinstance(cell.value, int | float):
                cell.number_format = '0.00"%"' if cell.column < 8 else '0.00" pp"'
        sheet.row_dimensions[row[0].row].height = 32
    notes = workbook.create_sheet("Provenance")
    for item in ["Status: " + evidence["status"], "Model: " + catalog["model"], *limitations]:
        notes.append([item])
    for setting in effective:
        notes.append(setting)
    notes.column_dimensions["A"].width = 110
    notes.column_dimensions["B"].width = 50
    notes.column_dimensions["C"].width = 100
    if ter_summary:
        audit = workbook.create_sheet("TER reference audit")
        audit.append(
            [
                "Dataset",
                "Reference %",
                "TER %",
                "DTER %",
                "TER delta pp",
                "DTER delta pp",
                "TER match 2dp",
                "DTER match 2dp",
            ]
        )
        for r in ter_summary["datasets"]:
            audit.append(
                [
                    r["dataset"],
                    r["reference_percent"],
                    r["ter"]["percent"],
                    r["dter"]["percent"],
                    r["ter_delta_pp"],
                    r["dter_delta_pp"],
                    r["ter_matches_reference_2dp"],
                    r["dter_matches_reference_2dp"],
                ]
            )
        audit.column_dimensions["A"].width = 86
        for col in "BCDEFGH":
            audit.column_dimensions[col].width = 19
        audit.freeze_panes = "B2"
        audit.auto_filter.ref = "A1:H13"
        for cell in audit[1]:
            cell.font = Font(color="FFFFFF", bold=True)
            cell.fill = PatternFill("solid", fgColor="173A5E")
        for cells in audit.iter_rows(min_row=2):
            for cell in cells:
                cell.alignment = Alignment(vertical="center", wrap_text=True)
                if 2 <= cell.column <= 6:
                    cell.number_format = "0.000000"
            audit.row_dimensions[cells[0].row].height = 32
    workbook.save(args.output / "comparison.xlsx")
    # Render the workbook's saved values, then prove numeric equality to evidence.
    saved = openpyxl.load_workbook(args.output / "comparison.xlsx", data_only=True)
    if ter_summary:
        expected_audit = list(workbook["TER reference audit"].values)
        actual_audit = list(saved["TER reference audit"].values)
        for expected, actual in zip(expected_audit, actual_audit, strict=True):
            for wanted, value in zip(expected, actual, strict=True):
                assert abs(value - wanted) < 1e-10 if isinstance(wanted, float) else value == wanted
        (data / "ter_reference_audit.json").write_text(json.dumps(actual_audit, indent=2) + "\n")
    displayed = []
    for actual, expected in zip(saved["ShortAudio 12"].iter_rows(min_row=2, values_only=True), canonical, strict=True):
        for value, key in zip(actual, KEYS, strict=True):
            wanted = expected[key]
            assert (
                value == "Pending"
                if wanted is None
                else abs(value - wanted) < 1e-10
                if isinstance(wanted, float)
                else value == wanted
            )
        displayed.append([str(v) if i < 3 or isinstance(v, str) else f"{v:.2f}" for i, v in enumerate(actual)])
    (data / "workbook_render.json").write_text(json.dumps(displayed, indent=2) + "\n")

    def draw_table(values, figsize, font):
        fig, ax = plt.subplots(figsize=figsize)
        ax.axis("off")
        formatted = [
            [
                v if i != 1 else "\n".join(textwrap.wrap(v, 42, break_long_words=True, break_on_hyphens=False))
                for i, v in enumerate(row)
            ]
            for row in values
        ]
        table = ax.table(
            cellText=formatted,
            colLabels=[
                h.replace(" ref %", "\nref %")
                .replace(" WER %", "\nWER %")
                .replace(" DTER %", "\nDTER %")
                .replace(" delta pp", "\ndelta pp")
                for h in HEADERS
            ],
            colWidths=[0.06, 0.37, 0.045, 0.095, 0.11, 0.105, 0.105, 0.11],
            cellLoc="right",
            bbox=[0, 0.16, 1, 0.75],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(font)
        for (r, c), cell in table.get_celld().items():
            cell.set_linewidth(0.35)
            cell.set_edgecolor("#c7d3df")
            if r == 0:
                cell.set_facecolor("#173a5e")
                cell.set_text_props(color="white", weight="bold")
            else:
                cell.set_facecolor("#e9f1f8" if r % 2 else "white")
                if c < 2:
                    cell.set_text_props(ha="left")
                if formatted[r - 1][0] == "Mean":
                    cell.set_facecolor("#dae9dc")
                    cell.set_text_props(weight="bold")
        fig.text(
            0.025,
            0.955,
            "ShortAudio DTEST | 2611S3A step 40 | " + evidence["status"],
            size=font + 4,
            weight="bold",
            color="#173a5e",
        )
        fig.text(
            0.025,
            0.035,
            "Display WER: MoE reference + current display reco (-d). "
            "TER/DTER use display refs and include case/punctuation/ITN.\n"
            + (
                "Japanese/Korean: user-authorized historical MoE TSV refs; original lexical fields unchanged.\n"
                if summary and summary.get("reference_protocol")
                else "Japanese/Korean WER Pending: original lexical refs empty; all 2,052 recordings retained.\n"
            )
            + "Reference: supplied 2611-stage2-v2 (2611s3a) column only; 12-set mean 8.6616667%.\n"
            "Historical scorer/decoding unknown. " + match_caption + "Mean: all 12 sets equally; "
            "delta: measured WER minus supplied S3A reference.",
            size=font - 1,
            linespacing=1.5,
        )
        fig.subplots_adjust(left=0.025, right=0.985, bottom=0, top=1)
        return fig

    full = draw_table(displayed, (19, 10), 10.5)
    full.savefig(figures / "evaluation_comparison_table.png", dpi=160)
    plt.close(full)
    with PdfPages(args.output / "report.pdf") as pdf:
        for group in (displayed[:6], displayed[6:]):
            fig = draw_table(group, (11.69, 8.27), 9.5)
            pdf.savefig(fig)
            plt.close(fig)
    document = fitz.open(args.output / "report.pdf")
    assert len(document) == 2
    extracted = "".join(page.get_text() for page in document)
    assert all(r["dataset"] in extracted.replace("\n", "") for r in rows)
    renders = []
    for i, page in enumerate(document):
        dest = figures / f"pdf_page_{i + 1}.png"
        page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5)).save(dest)
        renders.append(str(dest))
    evidence["verification"] = dict(
        workbook_numeric_match=True,
        pdf_pages=len(document),
        pdf_text_characters=len(extracted),
        pdf_page_renders=renders,
        renderer="matplotlib PdfPages; A4 landscape",
        pptx_generated=False,
    )
    (args.output / "evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
    md = [
        "# ShortAudio DTEST — 2611S3A step 40",
        "",
        "Status: " + evidence["status"],
        "",
        "| " + " | ".join(HEADERS) + " |",
        "|" + "---|" * len(HEADERS),
    ]
    md += ["| " + " | ".join(row) + " |" for row in displayed]
    if ter_summary:
        md += [
            "",
            "## TER/DTER reference reconciliation",
            "",
            "The historical column's metric is unconfirmed. The following checks compare numerical values only.",
            "",
            "| Dataset | TER delta pp | DTER delta pp | TER match (2dp) | DTER match (2dp) |",
            "|---|---:|---:|---|---|",
        ]
        for r in ter_summary["datasets"]:
            md.append(
                f"| {r['dataset']} | {r['ter_delta_pp']:+.6f} | {r['dter_delta_pp']:+.6f} | "
                f"{r['ter_matches_reference_2dp']} | {r['dter_matches_reference_2dp']} |"
            )
    md += [
        "",
        "\n".join("- " + v for v in limitations),
        "",
        "## Effective settings",
        "",
        "| Setting | Historical reference | Current evaluation |",
        "|---|---|---|",
    ]
    md += ["| " + " | ".join(row) + " |" for row in effective]
    md += [
        "",
        "Model: `" + catalog["model"] + "`",
        "",
        "![Full comparison](figures/evaluation_comparison_table.png)",
        "",
    ]
    (args.output / "report.md").write_text("\n".join(md))
    print(json.dumps(dict(output=str(args.output), status=evidence["status"], verification=evidence["verification"])))


if __name__ == "__main__":
    main()
