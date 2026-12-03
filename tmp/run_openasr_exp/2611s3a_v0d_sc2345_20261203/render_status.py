"""Plot audited completed OpenLong metrics; no inferred/pending WER points."""

import datetime
import json
import textwrap
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

R = Path(__file__).resolve().parent
shared = json.loads((R / "state.json").read_text())
out = R / "reports"
out.mkdir(exist_ok=True)
names = ["V0D", "SC2", "SC3", "SC4", "SC5"]
roots = [R / "baseline"] + [Path(x).parent for x in shared["runs"]]
ds = shared["comparison_datasets"]
points = {}
states = {}
now = datetime.datetime.now(datetime.timezone.utc).isoformat()
for name, root in zip(names, roots, strict=False):
    states[name] = json.loads((root / "state.json").read_text())
    p = root / "current_validation_artifacts.json"
    rows = json.loads(p.read_text())["results"] if p.exists() else []
    points[name] = [
        x
        for x in rows
        if x["dataset"] in ds and x["coverage"].get("write_complete_verified") and x["coverage"].get("baseline_matched")
    ]
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.2})
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, d in zip(axes, ds, strict=False):
    for name in names:
        vv = sorted((x for x in points[name] if x["dataset"] == d), key=lambda x: x["step"])
        style = shared["styles"][name]
        ax.plot([x["step"] for x in vv], [100 * x["native"] for x in vv], label=name, **style)
    ax.set(title=d, xlabel="Completed validation at optimizer step", ylabel="WER (%)")
    ax.legend(fontsize=8)
fig.suptitle("V0D / fixed SC2–SC5 | audited completed validation only")
fig.tight_layout()
fig.savefig(out / "status_datasets.png", dpi=150)
plt.close(fig)
fig, ax = plt.subplots(figsize=(8, 4))
macro = {}
for name in names:
    grouped = {}
    for x in points[name]:
        grouped.setdefault(x["step"], {})[x["dataset"]] = x["native"]
    v = sorted((step, 100 * sum(values.values()) / 3) for step, values in grouped.items() if set(values) == set(ds))
    macro[name] = v
    ax.plot([a for a, b in v], [b for a, b in v], label=name, **shared["styles"][name])
ax.set(
    title="OpenLong macro WER (three datasets, same step)",
    xlabel="Completed validation at optimizer step",
    ylabel="Macro WER (%)",
)
ax.legend()
fig.tight_layout()
fig.savefig(out / "status_macro.png", dpi=150)
plt.close(fig)
columns = ["Run", "Rows", "BS / n", "GPUs", "Target", "Native step", "Phase", "Data views"]
rows = []
for name in names:
    s = states[name]
    rows.append(
        [
            name,
            str(s["training_rows"]),
            "128 / 8",
            "2 x 8",
            str(s["target_step"]),
            str(s.get("optimizer_step")) if s.get("optimizer_step") is not None else "pending",
            s.get("phase", "unknown"),
            "mixed SC2/3 repeated" if name == "V0D" else f"{name}; 2 partitions/original",
        ]
    )
fig, ax = plt.subplots(figsize=(16, 3.8))
ax.axis("off")
tab = ax.table(
    cellText=rows,
    colLabels=columns,
    loc="center",
    cellLoc="center",
    colWidths=[0.06, 0.08, 0.08, 0.06, 0.06, 0.09, 0.28, 0.25],
)
tab.auto_set_font_size(False)
tab.set_fontsize(9)
tab.scale(1, 2)
for i, name in enumerate(names, 1):
    tab[i, 0].set_facecolor(shared["styles"][name]["color"])
ax.set_title(
    "Shared: GSPO / ReMax | LR 2.4e-6 | LoRA 320/640 | generated H2 | save100 / val200\nNew runs: Earnings "
    "49,736 + FL 5,424 + Fisher 51,988 + noisy LS 20,424 + AISHELL 10,000",
    fontsize=11,
)
fig.text(
    0.01,
    0.02,
    "New runs use full Earnings/FL views; short clips reduce segment count. One epoch, drop last 100 "
    "rows.\nV0D uses older source coverage/quotas (131,230 rows); comparisons also reflect these changes. UTC " + now,
    fontsize=8,
)
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(out / "status_config.png", dpi=150)
plt.close(fig)
latest = []
for name in names:
    complete = macro[name]
    step = complete[-1][0] if complete else None
    selected = {x["dataset"]: 100 * x["native"] for x in points[name] if x["step"] == step}
    s = states[name]
    latest.append(
        [
            name,
            f"{s.get('optimizer_step') if s.get('optimizer_step') is not None else 'pending'}/{s['target_step']}",
            str(step) if step is not None else "pending",
        ]
        + [f"{selected[d]:.3f}" if d in selected else "—" for d in ds]
        + [f"{complete[-1][1]:.3f}" if complete else "—"]
    )
# Reference-style table: use the same audited points and cached training observations.

background = "#F4F7FB"
ink = "#1C3147"
muted = "#5B708B"
header = "#203249"
table_columns = [
    "Experiment",
    "Main change vs baseline",
    "Average\nWER (%) ↓",
    "Current training\nstep / target",
    "Validation\ncheckpoint step",
    "Earnings21",
    "Earnings22",
    "CORAAL",
]
table_rows = []
for name, original in zip(names, latest, strict=False):
    step_display = original[1].replace("pending", "Pending").replace("/", " / ")
    change = "Reference: Mixed SC2/3" if name == "V0D" else f"V0D: Fixed {name}; full Earnings/FL"
    table_rows.append(
        [
            name,
            textwrap.fill(change, width=57),
            original[-1],
            step_display,
            original[2].replace("pending", "Pending"),
            *original[3:6],
        ]
    )


def display_time(raw):
    if not raw:
        return "Unknown"
    value = datetime.datetime.fromisoformat(raw.replace("Z", "+00:00"))
    return value.astimezone(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M %Z")


validation_times = []
training_times = []
for name, root in zip(names, roots, strict=False):
    if states[name].get("last_checked_utc"):
        training_times.append(states[name]["last_checked_utc"])
    artifact = root / "current_validation_artifacts.json"
    if artifact.exists() and points[name]:
        audited = json.loads(artifact.read_text())
        if audited.get("observed_utc"):
            validation_times.append(audited["observed_utc"])
validation_time = display_time(max(validation_times) if validation_times else None)
training_time = display_time(max(training_times) if training_times else None)
table_data = {
    "columns": table_columns,
    "rows": table_rows,
    "styles": shared["styles"],
    "metric_unit": "WER percent",
    "average": "Equal-weight mean of three datasets at one audited step",
    "training_evidence_local": training_time,
    "validation_evidence_local": validation_time,
    "timezone": "America/Los_Angeles",
    "source_data": str(out / "status_evidence.json"),
    "layout": "reference-style navy header; tinted rows; emphasized average and training progress",
}
(out / "latest_openlong_table_data.json").write_text(json.dumps(table_data, indent=2) + "\n")
# Render from the saved table data; styling does not collect or alter metrics.
table_data = json.loads((out / "latest_openlong_table_data.json").read_text())
fig = plt.figure(figsize=(16.64, 7.6), facecolor=background)
fig.text(
    0.035,
    0.91,
    "OpenLong · latest completed validation checkpoints",
    color=ink,
    fontsize=22,
    fontweight="bold",
    ha="left",
)
fig.text(
    0.035,
    0.815,
    "WER (%) ↓  ·  Row colors match validation curves  ·  Pending until all three datasets are audited",
    color=muted,
    fontsize=11.5,
    ha="left",
)
ax = fig.add_axes([0.035, 0.255, 0.93, 0.465])
ax.axis("off")
widths = [0.105, 0.305, 0.078, 0.135, 0.12, 0.086, 0.086, 0.085]
tab = ax.table(
    cellText=table_data["rows"], colLabels=table_data["columns"], cellLoc="center", colWidths=widths, bbox=[0, 0, 1, 1]
)
tab.auto_set_font_size(False)
for (row, column), cell in tab.get_celld().items():
    cell.set_edgecolor("white")
    cell.set_linewidth(1.7)
    if row == 0:
        cell.set_facecolor(header)
        cell.set_text_props(color="white", fontsize=11.5, fontweight="bold")
        cell.set_height(0.19)
    else:
        name = names[row - 1]
        rgb = to_rgb(shared["styles"][name]["color"])
        tint = 0.25 if column == 2 else 0.105
        cell.set_facecolor(tuple(1 - tint * (1 - value) for value in rgb))
        cell.set_text_props(color=ink, fontsize=12.5)
        cell.set_height(0.162)
        if column == 0:
            cell.set_text_props(color=shared["styles"][name]["color"], fontweight="bold", fontsize=14)
        elif column in (2, 3):
            cell.set_text_props(fontweight="bold", fontsize=14)
        elif column == 1:
            cell.set_text_props(ha="left", fontsize=11.5)
            cell.PAD = 0.04
fig.text(
    0.035,
    0.178,
    "Training progress = latest observed completed optimizer step; validation checkpoint is shown separately.\n"
    "Average = (Earnings21 + Earnings22 + CORAAL) / 3 at the same completed validation step.\n"
    "New runs use full Earnings / FL two-view pools; Fisher quota is unchanged. Short clips use fewer "
    "segments (≥1 s each).\n"
    "V0D has different source coverage and training budget. Values shown are saved audited evidence.",
    color=muted,
    fontsize=10.5,
    ha="left",
    va="top",
    linespacing=1.35,
)
fig.text(
    0.965,
    0.045,
    f"Validation evidence: {validation_time}  |  Training evidence: {training_time}",
    color=muted,
    fontsize=10,
    ha="right",
)
fig.savefig(out / "latest_openlong_table.png", dpi=140, facecolor=background)
plt.close(fig)
(out / "status_evidence.json").write_text(
    json.dumps(
        {
            "rendered_utc": now,
            "audited_points": points,
            "macro_wer_percent": macro,
            "latest_table": latest,
            "state_paths": [str(x / "state.json") for x in roots],
            "comparison_caveat": shared["comparison_caveat"],
        },
        indent=2,
    )
    + "\n"
)
print("Rendered four figures and provenance:", out)
