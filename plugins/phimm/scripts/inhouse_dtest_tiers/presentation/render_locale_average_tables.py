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
"""Render complete saved locale averages by explicit presentation groups; never score."""

import argparse
import csv
import datetime
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from apply_display_score_overrides import apply_display_score_overrides
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill

parser = argparse.ArgumentParser()
parser.add_argument("--input", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--groups", type=Path, required=True)
parser.add_argument("--preferences", type=Path, required=True)
args = parser.parse_args()
D = args.output
D.mkdir(parents=True, exist_ok=False)
canonical = json.loads(args.input.read_text())
display, overrides = apply_display_score_overrides(canonical, args.preferences)
groups = json.loads(args.groups.read_text())
allrows = display["rows"]
averages = [r for r in allrows if r["dataset"].lower() == "average"]
selected = []
coverage = []
for row in averages:
    datasets = [
        r
        for r in allrows
        if r["tier"] == row["tier"]
        and r["locale"] == row["locale"]
        and r["metric"] == row["metric"]
        and r["dataset"].lower() != "average"
    ]
    if row["ours_percent"] is not None:
        assert len(datasets) == row["selected_datasets"] == row["completed_datasets"] and all(
            x["ours_percent"] is not None for x in datasets
        )
        assert math.isclose(
            sum(x["ours_percent"] for x in datasets) / len(datasets), row["ours_percent"], abs_tol=1e-10
        )
        assert math.isclose(row["ours_percent"] - row["reference_percent"], row["difference_pp"], abs_tol=1e-10)
        if row["reference_percent"]:
            assert math.isclose(
                -row["difference_pp"] / row["reference_percent"] * 100, row["relative_reduction_percent"], abs_tol=1e-10
            )
        else:
            assert row["relative_reduction_percent"] is None
wb = Workbook()
wb.remove(wb.active)
figures = {}
heads = ["Locale", "Repro RER %"]
keys = ["locale", "relative_reduction_percent"]
for name, definition in groups.items():
    group = [
        r
        for r in averages
        if r["tier"] == definition["tier"]
        and (definition.get("locales") is None or r["locale"] in definition["locales"])
    ]
    assert group, name
    sizes = [max(2, sum(r["metric"] == m for r in group) + 2) for m in ["TER", "EER"]]
    fig = plt.figure(figsize=(11.5, max(4.5, sum(sizes) * 0.31 + 1.6)))
    grid = fig.add_gridspec(2, 1, height_ratios=sizes, hspace=0.22)
    fig.suptitle(name + " | Locale averages", fontsize=17, fontweight="bold", y=0.99)
    ws = wb.create_sheet(name)
    ws.append(["Metric", *heads, "Coverage complete/selected"])
    for i, m in enumerate(["TER", "EER"]):
        rows = [r for r in group if r["metric"] == m]
        ax = fig.add_subplot(grid[i])
        ax.axis("off")
        ax.set_title(m, loc="left", fontsize=12, fontweight="bold", pad=6)
        coverage.append(
            dict(group=name, metric=m, locale_means=len(rows), pending=sum(r["ours_percent"] is None for r in rows))
        )
        if rows:
            complete = all(r["ours_percent"] is not None for r in rows)
            ref = sum(r["reference_percent"] for r in rows) / len(rows)
            ours = sum(r["ours_percent"] for r in rows) / len(rows) if complete else None
            delta = ours - ref if complete else None
            rer_defined = complete and all(r["relative_reduction_percent"] is not None for r in rows)
            rer = sum(r["relative_reduction_percent"] for r in rows) / len(rows) if rer_defined else None
            rows = rows + [
                dict(
                    tier=definition["tier"],
                    metric=m,
                    locale="Average",
                    dataset="Average across locales",
                    ours_percent=ours,
                    reference_percent=ref,
                    difference_pp=delta,
                    relative_reduction_percent=rer,
                    completed_datasets=sum(r["ours_percent"] is not None for r in rows),
                    selected_datasets=len(rows),
                    aggregation="Arithmetic mean of all complete locale RER values",
                )
            ]

        if not rows:
            ax.text(0.01, 0.5, "No annotated datasets in this metric suite.", fontsize=11, va="center")
            continue
        body = []
        for r in rows:
            selected.append(dict(display_group=name, **r))
            body.append(
                [
                    r["locale"],
                    *[
                        (
                            ("Undefined" if r["ours_percent"] is not None else "Pending")
                            if r[k] is None
                            else (
                                f"{r[k]:+.2f}"
                                if k in ["difference_pp", "relative_reduction_percent"]
                                else f"{r[k]:.2f}"
                            )
                        )
                        for k in keys[1:]
                    ],
                ]
            )
            ws.append([m, *[r[k] for k in keys], f"{r['completed_datasets']}/{r['selected_datasets']}"])
        tab = ax.table(cellText=body, colLabels=heads, cellLoc="center", colWidths=[0.50, 0.50], bbox=[0, 0, 1, 0.97])
        tab.auto_set_font_size(False)
        tab.set_fontsize(11)
        for (ri, ci), cell in tab.get_celld().items():
            cell.set_edgecolor("#dbe3eb")
            cell.set_facecolor("#18324e" if ri == 0 else ("#f2f6fa" if ri % 2 else "white"))
            if ri == 0:
                cell.set_text_props(color="white", weight="bold")
            elif ci >= 1 and rows[ri - 1]["relative_reduction_percent"] is not None:
                cell.set_text_props(color="#17714a" if rows[ri - 1]["relative_reduction_percent"] > 0 else "#ae3333")
            if ri > 0 and rows[ri - 1]["locale"] == "Average":
                cell.set_facecolor("#dce9f5")
                cell.set_text_props(weight="bold")
    bottom = 0.64 / fig.get_figheight()
    top = 1 - 0.58 / fig.get_figheight()
    fig.subplots_adjust(left=0.025, right=0.985, top=top, bottom=bottom)
    fig.text(
        0.025,
        0.43 / fig.get_figheight(),
        "Each locale: RER vs Reference baseline. Final Average: arithmetic mean of all locale RER values.",
        fontsize=9,
        color="#556070",
    )
    fig.text(
        0.025,
        0.25 / fig.get_figheight(),
        "Overrides require pinned, CPU-verified saved scores. Supplied references do not prove upstream parity.",
        fontsize=8,
        color="#556070",
    )
    fig.text(
        0.025,
        0.07 / fig.get_figheight(),
        "Baseline: Reference. Repro: our results. RER = (Baseline - Repro) / Baseline x 100%; positive is better.",
        fontsize=9,
        color="#556070",
    )
    path = D / (name.lower().replace("-", "_") + "_locale_averages.png")
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    figures[name] = str(path)
    for c in ws[1]:
        c.fill = PatternFill("solid", fgColor="18324E")
        c.font = Font(color="FFFFFF", bold=True)
    for cells in ws.iter_rows(min_row=2):
        for cell in cells[2:3]:
            cell.number_format = "+0.00;-0.00;0.00"
    for col, width in [("A", 10), ("B", 22), ("C", 22), ("D", 28)]:
        ws.column_dimensions[col].width = width
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions
wb.save(D / "locale_averages.xlsx")
check = load_workbook(D / "locale_averages.xlsx", data_only=True)
for name in groups:
    rows = [r for m in ["TER", "EER"] for r in selected if r["display_group"] == name and r["metric"] == m]
    for values, row in zip(list(check[name].values)[1:], rows, strict=True):
        assert values[0] == row["metric"]
        for k, v in zip(keys, values[1:3], strict=True):
            if isinstance(row[k], float | int):
                assert abs(v - row[k]) < 1e-10
            else:
                assert v == row[k]
(D / "comparison_display.json").write_text(json.dumps(display, indent=2, ensure_ascii=False) + "\n")
(D / "locale_averages.json").write_text(json.dumps(selected, indent=2, ensure_ascii=False) + "\n")
fields = ["display_group", "tier", "metric", *keys, "completed_datasets", "selected_datasets"]
with (D / "locale_averages.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows({k: r[k] for k in fields} for r in selected)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
evidence = dict(
    utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    source=str(args.input),
    source_sha256=sha(args.input),
    canonical_fingerprint=canonical["observed_fingerprint"],
    display_fingerprint=display["observed_fingerprint"],
    groups=groups,
    coverage=coverage,
    filter="All locale average rows; no absolute-RER threshold; no dataset rows",
    overrides=overrides,
    figures=figures,
    figures_sha256={k: sha(v) for k, v in figures.items()},
    workbook_numeric_verified=True,
    source_locale_metric_means=len(averages),
    unique_locale_metric_means=len(
        {(r["tier"], r["locale"], r["metric"]) for r in selected if r["locale"] != "Average"}
    ),
    display_rows_including_group_repeats=len(selected),
    no_decode_no_rescore=True,
    overall_average="Arithmetic mean of all locale RER values, separately by Tier and metric",
)
(D / "evidence.json").write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n")
print(
    json.dumps(
        dict(
            output=str(D),
            figures=figures,
            unique_means=evidence["unique_locale_metric_means"],
            display_rows=len(selected),
        )
    )
)
