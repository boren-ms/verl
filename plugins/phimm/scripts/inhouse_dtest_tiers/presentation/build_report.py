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
"""Package saved RER figures into an auditable document; never score or launch jobs."""

import argparse
import hashlib
import io
import json
import math
import shutil
import textwrap
from pathlib import Path

import fitz
from PIL import Image, ImageDraw


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_report(tables, output, full_history, config_diff):
    evidence = json.loads((tables / "evidence.json").read_text())
    rows = json.loads((tables / "locale_averages.json").read_text())
    groups = list(evidence["groups"])
    assert groups and set(groups) <= {"T1", "T2", "T3", "T4"}
    assert evidence["workbook_numeric_verified"]
    assert evidence["no_decode_no_rescore"]
    assert len(rows) == evidence["unique_locale_metric_means"] + 2 * len(groups)
    differences = json.loads(config_diff.read_text())
    assert isinstance(differences, list) and all(isinstance(row, dict) and "setting" in row for row in differences)
    for group in groups:
        for metric in ("TER", "EER"):
            subset = [r for r in rows if r["display_group"] == group and r["metric"] == metric]
            summary = [r for r in subset if r["locale"] == "Average"]
            locales = [r for r in subset if r["locale"] != "Average"]
            assert len(summary) == 1 and locales
            if all(r["relative_reduction_percent"] is not None for r in locales):
                mean = sum(r["relative_reduction_percent"] for r in locales) / len(locales)
                assert math.isclose(mean, summary[0]["relative_reduction_percent"], abs_tol=1e-10)
            else:
                assert summary[0]["relative_reduction_percent"] is None

    output.mkdir(parents=True, exist_ok=False)
    (output / "figures").mkdir()
    (output / "data").mkdir()
    (output / "pages").mkdir()
    for filename in ("locale_averages.json", "locale_averages.csv", "comparison_display.json", "evidence.json"):
        shutil.copy2(tables / filename, output / "data" / filename)
    shutil.copy2(tables / "locale_averages.xlsx", output / "comparison.xlsx")
    shutil.copy2(full_history, output / "comparison_full_history.xlsx")
    shutil.copy2(config_diff, output / "config_diff.json")

    # Keep supplied PNGs intact. Split long figures across document pages at
    # a row boundary, using the visible table grid to avoid cutting text.
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((28, 34), "Configuration differences", fontsize=14)
    top = 55
    config_lines = []
    for row in differences:
        details = "; ".join(f"{key}: {value}" for key, value in row.items() if key != "setting")
        config_lines.append((str(row["setting"]), details))
    if not config_lines:
        config_lines = [("Unknown", "No configuration differences supplied; this does not establish upstream parity.")]
    for setting, details in config_lines:
        # Full structured values remain in config_diff.json; keep the document readable.
        setting = "\n".join(textwrap.wrap(textwrap.shorten(setting, width=100), width=22))
        details = "\n".join(textwrap.wrap(textwrap.shorten(details, width=600), width=78))
        height = max(len(setting.splitlines()), len(details.splitlines())) * 12 + 16
        if top + height > 610:
            page = doc.new_page(width=595, height=842)
            page.insert_text((28, 34), "Configuration differences (continued)", fontsize=14)
            top = 55
        for left, right, value in ((28, 150, setting), (150, 567, details)):
            rect = fitz.Rect(left, top, right, top + height)
            page.draw_rect(rect, color=(0.7, 0.75, 0.8))
            assert page.insert_textbox(rect + (5, 5, -5, -5), value, fontsize=9) >= 0
        top += height
    page.insert_text((28, top + 32), "Validation: locale RER comparison", fontsize=14)
    assert (
        page.insert_textbox(
            fitz.Rect(28, top + 48, 567, top + 165),
            "Baseline: supplied Reference. Target label: Repro.\n"
            "RER = (Reference - Repro) / Reference x 100%; positive is better.\n"
            "Final Average = arithmetic mean of unrounded locale RERs within each Tier / metric.\n"
            "TER and EER remain separate. Only complete locale coverage enters an Average.\n"
            "Scope and saved-score selections are retained in data/evidence.json.\n"
            "Supplied reference values alone do not prove upstream parity.",
            fontsize=10,
        )
        >= 0
    )
    fragments = []
    for group in groups:
        source = tables / (group.lower() + "_locale_averages.png")
        assert sha256(source) == evidence["figures_sha256"][group]
        target = output / "figures" / source.name
        shutil.copy2(source, target)
        image = Image.open(source).convert("RGB")
        # At A4 portrait width, this yields at least the source's native
        # table font size scaled by 539 / source.width (about 7 points).
        max_height = int(755 * image.width / 539)
        start = 0
        while start < image.height:
            end = min(start + max_height, image.height)
            if end < image.height:
                # Row-grid separators are the lowest-density scanlines.
                candidates = range(end - 1, end - 51, -1)
                end = min(
                    candidates,
                    key=lambda y: sum(min(image.getpixel((x, y))) < 150 for x in range(50, image.width - 50, 5)),
                )
            crop = image.crop((0, start, image.width, end))
            buffer = io.BytesIO()
            crop.save(buffer, format="PNG")
            page = doc.new_page(width=595, height=842)
            page.insert_text((28, 27), f"Validation | {group} | Repro RER (%)", fontsize=12)
            if start:
                page.insert_text((28, 42), "Continued; locale order and values are unchanged.", fontsize=8)
            height = crop.height * 539 / crop.width
            page.insert_image(fitz.Rect(28, 55, 567, 55 + height), stream=buffer.getvalue())
            page.insert_text(
                (28, 820), "Reference baseline; positive RER is better. Full values retained in evidence.", fontsize=8
            )
            fragments.append(dict(group=group, first_pixel=start, last_pixel=end, page=len(doc)))
            start = end
    doc.save(output / "report.pdf")
    text = "\n".join(page.get_text() for page in doc)
    assert "Configuration differences" in text and "Validation" in text
    thumbs = []
    for index, page in enumerate(doc):
        page_path = output / "pages" / f"page_{index + 1}.png"
        page.get_pixmap(matrix=fitz.Matrix(1.3, 1.3)).save(page_path)
        thumb = Image.open(page_path).convert("RGB")
        thumb.thumbnail((320, 460))
        thumbs.append(thumb)
    sheet = Image.new("RGB", (320 * min(3, len(thumbs)), 480 * math.ceil(len(thumbs) / 3)), "#dddddd")
    draw = ImageDraw.Draw(sheet)
    for index, thumb in enumerate(thumbs):
        xy = ((index % 3) * 320, (index // 3) * 480)
        sheet.paste(thumb, (xy[0], xy[1] + 15))
        draw.text(xy, f"Page {index + 1}", fill="black")
    sheet.save(output / "pages" / "contact_sheet.png")
    markdown = [
        "# Inhouse: locale-average Repro RER",
        "",
        "## Configuration differences",
        "",
        "Configuration differences are preserved in [config_diff.json](config_diff.json).",
        "Saved-score selections and source identities are preserved in [data/evidence.json](data/evidence.json).",
        "",
        "## Validation",
        "",
        "Reference is the baseline; our results are Repro. Only RER (%) is displayed; positive is better.",
        "The final Average is the arithmetic mean of all unrounded locale RERs within each Tier and metric.",
        "TER and EER remain separate. Selected Tiers: " + ", ".join(groups) + ".",
        "",
    ]
    for group in groups:
        markdown.extend([f"![{group}](figures/{group.lower()}_locale_averages.png)", ""])
    markdown.extend(
        [
            "Supplied reference values alone do not establish matched upstream evaluation conditions.",
            "No decoding, CPU scoring, resource mutation, or canonical-data change was performed for this report.",
            "",
            "[PDF](report.pdf) | [RER workbook](comparison.xlsx) | [Full history](comparison_full_history.xlsx)",
            "[Evidence](evidence.json) | [Configuration differences](config_diff.json)",
        ]
    )
    (output / "report.md").write_text("\n".join(markdown) + "\n")
    evidence.update(
        report_input=str(tables),
        report_pdf_sha256=sha256(output / "report.pdf"),
        full_history_sha256=sha256(output / "comparison_full_history.xlsx"),
        config_diff_sha256=sha256(output / "config_diff.json"),
        pdf=dict(pages=len(doc), text_characters=len(text), fragments=fragments, pptx_generated=False),
        verification="NUMERIC_VERIFIED_PENDING_VISUAL_REVIEW",
        experiment_access="Saved files only; no evaluation or resource operations",
    )
    (output / "evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full-history", type=Path, required=True)
    parser.add_argument("--config-diff", type=Path, required=True)
    args = parser.parse_args()
    print(build_report(args.tables, args.output, args.full_history, args.config_diff))
