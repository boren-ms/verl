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
"""Reproduce the two Step40 baseline comparison figures from fixed-code counts."""

import argparse
import hashlib
import json
import math
from pathlib import Path

EER_DATASETS = ["banking", "medical", "shiproom", "product", "meetings"]
TER_DATASETS = ["conversation", "meetings", "product", "shiproom", "dictation"]
REFERENCE_EER_DATASETS = ["banking", "medical", "meetings", "product", "shiproom"]
BLUE = "#193E60"
GREEN = "#137B43"
RED = "#B52323"


def load(path):
    return json.loads(path.read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rates(run, datasets, metric):
    """Use native dataset totals, then average dataset rates with equal weights."""
    prefix = "dter" if metric == "ter" else "eer"
    rows = {row["dataset"]: row for row in run["datasets"]}
    values = {}
    for dataset in datasets:
        row = rows[dataset]
        errors, references = row[f"{prefix}_n_err"], row[f"{prefix}_n_ref"]
        if errors < 0 or references <= 0:
            raise ValueError(f"Invalid native counts: {dataset} {metric}")
        value = errors / references
        if not math.isclose(value, row[metric], rel_tol=0, abs_tol=1e-14):
            raise ValueError(f"Saved rate differs from native counts: {dataset} {metric}")
        values[dataset] = value
    values["average"] = sum(values.values()) / len(datasets)
    if not math.isclose(values["average"], run[f"average_{metric}"], rel_tol=0, abs_tol=1e-14):
        raise ValueError(f"Saved {metric} average is not the equal dataset mean")
    return values


def comparison_data(summary, reference):
    """Keep our decoded baseline as control; compare references in a separate view."""
    if not summary["complete"]:
        raise ValueError("A completed fixed-code rescore summary is required")
    suites = summary["suites"]
    own = suites["eer"]["baseline"]
    ctx = suites["eer"]["chainfull"]
    baseline_rates = {metric: rates(own, EER_DATASETS, metric) for metric in ["ter", "eer"]}
    context_rates = {metric: rates(ctx, EER_DATASETS, metric) for metric in ["ter", "eer"]}
    primary = []
    for dataset in EER_DATASETS + ["average"]:
        values = []
        for metric in ["ter", "eer"]:
            baseline = baseline_rates[metric][dataset]
            target = context_rates[metric][dataset]
            values.extend([baseline, target, 1 - target / baseline])
        primary.append([label(dataset), *values])

    ter_reference = rates(suites["ter"]["sft40_saved"], TER_DATASETS, "ter")
    our_ter = rates(suites["ter"]["baseline"], TER_DATASETS, "ter")
    if reference["checkpoint_step"] != 40 or set(reference["dataset_percent"]) != set(EER_DATASETS):
        raise ValueError("Expected the supplied Step40 five-dataset EER reference")
    eer_reference = {key: value / 100 for key, value in reference["dataset_percent"].items()}
    eer_reference["average"] = sum(eer_reference.values()) / len(EER_DATASETS)
    if not math.isclose(
        eer_reference["average"] * 100, reference["reported_average_percent"], rel_tol=0, abs_tol=0.005
    ):
        raise ValueError("Supplied EER reference average does not match the dataset mean")
    separate = {}
    for metric, datasets, ref, ours in [
        ("ter", TER_DATASETS, ter_reference, our_ter),
        ("eer", REFERENCE_EER_DATASETS, eer_reference, baseline_rates["eer"]),
    ]:
        separate[metric] = [
            [label(dataset), ref[dataset], ours[dataset], 100 * (ours[dataset] - ref[dataset])]
            for dataset in datasets + ["average"]
        ]
    return {"baseline_vs_ctx_rl": primary, "reference_vs_our_decode": separate}


def label(dataset):
    return "Equal average (5 datasets)" if dataset == "average" else dataset.title()


def pct(value):
    return f"{100 * value:.2f}%"


def style_table(ax, columns, rows, widths, font_size=11):
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=columns, loc="center", cellLoc="center", colWidths=widths)
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    for (row, _column), cell in table.get_celld().items():
        cell.set_edgecolor("#CEDBE5")
        cell.set_height(0.15 if row == 0 else 0.105)
        if row == 0:
            cell.set_facecolor(BLUE)
            cell.set_text_props(color="white", weight="bold")
        elif row == len(rows):
            cell.set_facecolor("#E2EFDE")
            cell.set_text_props(weight="bold")
    return table


def render(data, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, ax = plt.subplots(figsize=(17.2, 5.5))
    figure.suptitle("In-house EER suite | Our Step40 v2 baseline vs Ctx RL (chain −1)", fontsize=19, y=0.98)
    columns = [
        "Dataset / aggregation",
        "Our baseline\nTER",
        "Ctx RL\nTER",
        "TER relative\nreduction",
        "Our baseline\nEER",
        "Ctx RL\nEER",
        "EER relative\nreduction",
    ]
    values = data["baseline_vs_ctx_rl"]
    rows = [[row[0], *map(pct, row[1:])] for row in values]
    table = style_table(ax, columns, rows, [0.23] + [0.77 / 6] * 6)
    for index, row in enumerate(values, 1):
        for column in [3, 6]:
            value = row[column]
            table[index, column].set_text_props(color=RED if value < 0 else GREEN if value > 0 else "#333333")
    figure.text(
        0.5,
        0.015,
        "Baseline = our Step40 v2 (40_merged) decode, no context. Equal five-dataset means. "
        "Positive relative reduction is better.",
        ha="center",
        fontsize=10,
    )
    figure.savefig(output / "baseline_vs_ctx_rl.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(18, 5.7))
    figure.suptitle("Step40 v2 baseline | Reference vs our decoding", fontsize=20, y=0.98)
    for ax, (metric, values) in zip(axes, data["reference_vs_our_decode"].items(), strict=True):
        ax.set_title(f"{metric.upper()} suite | five datasets", fontsize=15, pad=14)
        rows = [
            [row[0], pct(row[1]), pct(row[2]), "0.00" if abs(row[3]) < 0.005 else f"{row[3]:+.2f}"] for row in values
        ]
        table = style_table(
            ax,
            [
                "Dataset / aggregation",
                f"Reference\n{metric.upper()}",
                f"Our decoding\n{metric.upper()}",
                "Ours − ref.\n(pp)",
            ],
            rows,
            [0.4, 0.2, 0.2, 0.2],
        )
        for index, row in enumerate(values, 1):
            delta = row[3]
            table[index, 3].set_text_props(color="#333333" if abs(delta) < 0.005 else GREEN if delta < 0 else RED)
        caption = (
            "Reference TER: saved Step40 outputs rescored with fixed code.\n"
            "Both columns use TER 2.22.1; saved segment boundaries differ."
            if metric == "ter"
            else "Reference EER: user-supplied values rounded to two decimals.\n"
            "Our EER: SpeechInsight 2.28.4, nondisfluency, DisplayTranscription."
        )
        ax.text(0.5, -0.02, caption, ha="center", va="top", transform=ax.transAxes, fontsize=10)
    figure.text(
        0.5,
        0.015,
        "Each average is the equal mean of its five datasets. Different suites; three overlapping datasets. "
        "Negative delta means our decoding has lower error.",
        ha="center",
        fontsize=10,
    )
    figure.subplots_adjust(left=0.02, right=0.98, bottom=0.18, top=0.83, wspace=0.10)
    figure.savefig(output / "baseline_reference_vs_our_decode.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path, help="Directory containing fixed-code summary.json")
    parser.add_argument(
        "--output", required=True, type=Path, help="Destination for PNGs and canonical numeric evidence"
    )
    parser.add_argument("--reference", type=Path, default=Path(__file__).with_name("step40_eer_reference.json"))
    args = parser.parse_args()
    summary_path = args.run_root / "summary.json"
    data = comparison_data(load(summary_path), load(args.reference))
    args.output.mkdir(parents=True, exist_ok=True)
    evidence = {
        "summary_sha256": sha256(summary_path),
        "reference_sha256": sha256(args.reference),
        "renderer_sha256": sha256(Path(__file__)),
        "baseline": "Our Step40 v2 (40_merged) decoding, context disabled",
        "ctx_rl": "Final2082, generated text history2, chain_size=-1",
        "average": "Equal arithmetic mean of unrounded per-dataset rates",
        "reference_eer_precision": "Two-decimal input percentages; derived deltas are approximate",
        "reference_ter": "External Step40 saved decoding rescored with fixed TER 2.22.1",
        "external_limitations": (
            "Segment boundaries differ; effective decoding and checkpoint-export equivalence unresolved"
        ),
        "excluded_from_comparison": ["sft20_saved"],
        "values": data,
    }
    (args.output / "figure_data.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
    render(data, args.output)
    artifacts = {
        path.name: sha256(path)
        for path in args.output.iterdir()
        if path.name in {"baseline_vs_ctx_rl.png", "baseline_reference_vs_our_decode.png", "figure_data.json"}
    }
    (args.output / "artifact_sha256.json").write_text(json.dumps(artifacts, indent=2) + "\n")
    print(json.dumps({"output": str(args.output.resolve()), "artifacts": list(artifacts)}))


if __name__ == "__main__":
    main()
