#!/usr/bin/env python3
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

"""Build baseline-relative TER5/EER5 tables from finalized EN-US audits."""

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

SUITES = {
    "ter": ("conversation", "meetings", "product", "shiproom", "dictation"),
    "eer": ("banking", "medical", "meetings", "product", "shiproom"),
}
COUNTS = dict(
    zip(
        ("conversation", "meetings", "product", "shiproom", "dictation", "banking", "medical"),
        ((32, 731), (10, 740), (5, 596), (5, 734), (113, 774), (36, 626), (69, 1193)),
        strict=True,
    )
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def valid_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def rate(row, metric):
    prefix = "dter" if metric == "ter" else "eer"
    error, ref = (row[prefix + "_n_" + key] for key in ("err", "ref"))
    require(all(type(v) is int for v in (error, ref)) and error >= 0 and ref > 0, f"Invalid {metric} counts: {row}")
    return error / ref


def reduction(value, baseline):
    return 1 - value / baseline if baseline else None


def build(request_path):
    request_path = request_path.resolve()
    request = read(request_path)
    sources = {str(request_path): sha(request_path)}

    def resolve(value):
        path = Path(value)
        return (request_path.parent / path).resolve() if not path.is_absolute() else path.resolve()

    def audited(value):
        path = resolve(value)
        sources[str(path)] = sha(path)
        return read(path)

    cases = request["cases"]
    require(len(cases) >= 2, "Supply baseline first and at least one target")
    require(len({c["label"] for c in cases}) == len(cases), "Labels must be unique")
    columns = ["dataset", cases[0]["label"]]
    for case in cases[1:]:
        columns.extend((case["label"], case["label"] + " RR"))
    require(len(set(columns)) == len(columns), "Labels collide with dataset or generated RR columns")
    results, raw_counts, reference_control, manifest_control, recipe = [], {}, None, None, None
    for case in cases:
        label = case["label"]
        require(case["identity"].get("model_uri"), f"{label}: exact model URI required")
        summary = audited(case["summary"])
        parents = audited(case["parent_counts"])
        verification = audited(case["verification"])
        require(summary.get("complete") is True, f"{label}: incomplete summary")
        require(
            summary.get("new_native_counts_matched_cpu_rescore") is True, f"{label}: fixed native/CPU match required"
        )
        require(summary.get("primary_aggregation") == "equal_dataset_mean", "Wrong aggregation")
        require(summary.get("source_sha256"), f"{label}: missing source provenance")
        for value, digest in summary["source_sha256"].items():
            path = resolve(value)
            require(valid_hash(digest) and sha(path) == digest, f"Source SHA256 mismatch: {path}")
            sources[str(path)] = digest
        current_recipe = tuple(summary[k] for k in ("scorer_sha256", "reference", "prompt_style"))
        require(valid_hash(current_recipe[0]), "Invalid scorer hash")
        require(all(isinstance(v, str) and v for v in current_recipe), "Missing metric/reference/style identity")
        if recipe is None:
            recipe = current_recipe
        require(current_recipe == recipe, "Scorer/reference/prompt-style mismatch; separate comparisons")
        datasets = {d["dataset"]: d for d in summary["datasets"]}
        require(
            len(datasets) == len(summary["datasets"]) and set(datasets) == set(COUNTS),
            f"{label}: require exactly the canonical seven unique datasets",
        )
        manifests = {d["dataset"]: d["manifest_sha256"] for d in verification["datasets"]}
        require(
            len(manifests) == len(verification["datasets"])
            and set(manifests) == set(COUNTS)
            and all(valid_hash(v) for v in manifests.values()),
            "Invalid manifest coverage/hash",
        )
        signatures, seen = [], set()
        for row in parents:
            key = (row["dataset"], row["id"])
            require(key not in seen and row["dataset"] in COUNTS, f"Duplicate/unknown parent: {key}")
            seen.add(key)
            require(type(row["segments"]) is int and row["segments"] > 0, "Invalid segment count")
            require(
                valid_hash(row["reference_sha256"]) and valid_hash(row["hypothesis_sha256"]),
                "Invalid parent reference/hypothesis SHA256",
            )
            signatures.append([*key, row["segments"], row["reference_sha256"]])
            for metric, names in SUITES.items():
                if row["dataset"] in names or metric == "ter":
                    rate(row, metric)
        signatures.sort()
        if reference_control is None:
            reference_control, manifest_control = signatures, manifests
        require(signatures == reference_control, f"{label}: parent IDs/references/segments differ")
        require(manifests == manifest_control, f"{label}: source manifests differ")
        for name, ds in datasets.items():
            rows = [r for r in parents if r["dataset"] == name]
            actual = (len(rows), sum(r["segments"] for r in rows))
            require(
                actual == COUNTS[name] == (ds["parents"], ds["segments"]),
                f"{label}/{name}: canonical parent/segment counts differ",
            )
            for metric in ("ter", "eer") if name in SUITES["eer"] else ("ter",):
                prefix = "dter" if metric == "ter" else "eer"
                for kind in ("err", "ref"):
                    field = f"{prefix}_n_{kind}"
                    require(sum(r[field] for r in rows) == ds[field], f"{label}/{name}: {field} sum differs")
                require(
                    math.isclose(rate(ds, metric), ds[metric], rel_tol=0, abs_tol=1e-12),
                    f"{label}/{name}: saved {metric} rate differs from counts",
                )
        require(
            sum(datasets[n]["eer_n_ref"] for n in SUITES["eer"]) == 8584, f"{label}: EER reference entity count differs"
        )
        raw_counts[label] = parents
        results.append({"label": label, "identity": case["identity"], "datasets": datasets})

    tables = {}
    for metric, names in SUITES.items():
        table = []
        for name in (*names, "Equal mean (5)"):
            values = [
                rate(c["datasets"][name], metric)
                if name in names
                else math.fsum(rate(c["datasets"][n], metric) for n in names) / 5
                for c in results
            ]
            row = {"dataset": name}
            for i, case in enumerate(cases):
                row[case["label"]] = values[i]
                if i:
                    row[case["label"] + " RR"] = reduction(values[i], values[0])
            table.append(row)
        for case in cases:
            summary = read(resolve(case["summary"]))
            cached = summary.get("suites", {}).get(metric, {}).get("average_" + metric)
            require(
                cached is None or math.isclose(cached, table[-1][case["label"]], abs_tol=1e-12, rel_tol=0),
                f"{case['label']}: cached suite mean differs",
            )
        tables[metric] = table
    # Recheck after reading: the report must describe one immutable input snapshot.
    require(all(sha(Path(p)) == digest for p, digest in sources.items()), "Input changed during comparison")
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "title": request.get("title", "EN-US dtest"),
        "baseline": cases[0]["label"],
        "cases": results,
        "suites": SUITES,
        "aggregation": "equal_dataset_mean",
        "relative_reduction": "1 - target / baseline; ratio of means for suite row",
        "recipe": dict(zip(("scorer_sha256", "reference", "prompt_style"), recipe, strict=True)),
        "tables": tables,
        "parent_counts": raw_counts,
        "manifest_sha256": manifest_control,
        "reference_fingerprint": hashlib.sha256(json.dumps(reference_control).encode()).hexdigest(),
        "source_sha256": sources,
        "caveats": request.get("caveats", []),
        "verification_scope": (
            "Finalized summary/count/source consistency; native/prompt/context/durable audits supplied upstream"
        ),
    }


def render(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from openpyxl import Workbook, load_workbook
    from openpyxl.formatting.rule import ColorScaleRule
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    output.mkdir(parents=True, exist_ok=False)
    wb = Workbook()
    wb.remove(wb.active)
    views = {}
    for metric, table in report["tables"].items():
        names = report["suites"][metric]
        headers = [
            "Experiment",
            *[n.title() for n in names],
            f"Average {metric.upper()}",
            f"{metric.upper()} RR vs baseline",
        ]
        view = []
        for case in report["cases"]:
            label = case["label"]
            values = [
                label,
                *[row[label] for row in table[:-1]],
                table[-1][label],
                reduction(table[-1][label], table[-1][report["baseline"]]),
            ]
            view.append(dict(zip(headers, values, strict=True)))
        views[metric] = view
        ws = wb.create_sheet(metric.upper())
        ws.append(headers)
        for row in view:
            ws.append([row[k] for k in headers])
        ws.freeze_panes = "B2"
        ws.column_dimensions["A"].width = 28
        for cell in ws[1]:
            cell.fill = PatternFill("solid", fgColor="DCEAF7")
            cell.font = Font(bold=True, color="193E5D")
            cell.alignment = Alignment(horizontal="center", wrap_text=True)
        ws.row_dimensions[1].height = 30
        for row in ws.iter_rows(min_row=2, min_col=2):
            for cell in row:
                cell.number_format = "0.00%"
                cell.alignment = Alignment(horizontal="center")
                ws.column_dimensions[cell.column_letter].width = 17
                if cell.column == len(headers) - 1:
                    cell.fill = PatternFill("solid", fgColor="E1EFDF")
                    cell.font = Font(bold=True)
        rr_col = get_column_letter(len(headers))
        ws.conditional_formatting.add(
            f"{rr_col}2:{rr_col}{len(view) + 1}",
            ColorScaleRule(
                start_type="min",
                start_color="F8CACA",
                mid_type="num",
                mid_value=0,
                mid_color="FFFFFF",
                end_type="max",
                end_color="BFE5C7",
            ),
        )
        with (output / f"{metric}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            writer.writerows(view)
    ws = wb.create_sheet("RawCounts")
    fields = [
        "dataset",
        "id",
        "segments",
        "reference_sha256",
        "hypothesis_sha256",
        "dter_n_err",
        "dter_n_ref",
        "eer_n_err",
        "eer_n_ref",
    ]
    ws.append(["case", *fields])
    for label, rows in report["parent_counts"].items():
        for row in rows:
            ws.append([label, *[row.get(k) for k in fields]])
    ws = wb.create_sheet("Sources")
    ws.append(["path", "sha256"])
    for path, digest in report["source_sha256"].items():
        ws.append([path, digest])
    wb.save(output / "comparison.xlsx")
    check = load_workbook(output / "comparison.xlsx", data_only=True)
    rendered = {}
    for metric, table in views.items():
        for i, row in enumerate(table, 2):
            for j, value in enumerate(row.values(), 1):
                actual = check[metric.upper()].cell(i, j).value
                require(
                    actual == value
                    if not isinstance(value, float)
                    else math.isclose(actual, value, abs_tol=1e-14, rel_tol=0),
                    "Workbook readback differs",
                )
        # Render the editable workbook's verified values, not a second numeric source.
        headers = [c.value for c in check[metric.upper()][1]]
        data = list(check[metric.upper()].iter_rows(min_row=2, values_only=True))
        rendered[metric] = [dict(zip(headers, row, strict=True)) for row in data]
        fig, ax = plt.subplots(figsize=(13.8, 1.35 + 0.38 * len(data)))
        ax.axis("off")
        display_headers = [*headers[:-2], f"Average {metric.upper()}\n(equal, 5)", f"{metric.upper()} RR\nvs baseline"]
        body = [
            [v if j == 0 else ("N/A" if v is None else f"{v * 100:.2f}%") for j, v in enumerate(row)] for row in data
        ]
        artist = ax.table(
            cellText=body,
            colLabels=display_headers,
            loc="center",
            cellLoc="center",
            colWidths=[0.235, *([0.105] * 5), 0.12, 0.12],
        )
        artist.auto_set_font_size(False)
        artist.set_fontsize(10.5)
        artist.scale(1, 1.6)
        minima = {j: min(row[j] for row in data if row[j] is not None) for j in range(1, 7)}
        for (i, j), cell in artist.get_celld().items():
            cell.set_edgecolor("#C7D5E1")
            if i == 0:
                cell.set_facecolor("#DCEAF7")
                cell.set_text_props(color="#193E5D", weight="bold")
                cell.set_height(0.16)
                continue
            cell.set_facecolor("#F3F7FB" if i == 1 else "white")
            if j == 0:
                cell.set_text_props(ha="left", weight="bold" if i == 1 else "normal")
                cell.PAD = 0.035
            value = data[i - 1][j]
            if j == 6:
                cell.set_facecolor("#E1EFDF")
                cell.set_text_props(weight="bold")
            if j in minima and value == minima[j]:
                cell.set_text_props(weight="bold")
            if j == 7 and value is not None:
                cell.set_text_props(
                    color="#137F45" if value > 0 else "#C62828" if value < 0 else "#555555",
                    weight="bold" if i > 1 else "normal",
                )
        fig.suptitle(f"{report['title']} | {metric.upper()} suite", fontsize=14, y=0.98)
        fig.text(
            0.5,
            0.02,
            "Lower error is better. Average = equal mean of the five datasets. RR = relative reduction vs baseline.",
            ha="center",
            fontsize=9,
        )
        fig.savefig(output / f"{metric}.png", dpi=200, bbox_inches="tight", pad_inches=0.06)
        plt.close(fig)
    check.close()
    report["experiment_views"] = rendered
    report["workbook_numeric_readback_verified"] = True
    require(
        all(sha(Path(p)) == digest for p, digest in report["source_sha256"].items()), "Input changed during rendering"
    )
    (output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), "Output directory already exists; choose a fresh derived path")
    render(build(args.request), args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
