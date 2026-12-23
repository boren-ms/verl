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
"""Build the OpenASR comparison workbook: EN-LB7, ML-LB and LF main tables plus a legacy appendix.

Sheets: `headline` (EN-LB7 avg, ML-LB avg, LF avg, then legacy summaries), the three main
tables `EN-LB7`, `ML-LB` and `LF` (every dataset and average; ML-LB grouped by language;
LF lists the eight CORAAL subsets and the CORAAL macro), the legacy `appendix`, `model_info`
and `dataset_results`. CORAAL in LF is the macro WER (mean of the eight subset WERs,
`coraal`); the pooled CORAAL WER (`coraal_pooled`) is listed only in the appendix.

Appendix layout (`appendix` sheet; legacy sections only, no English block):
  Row 2  : Header | Baseline | <model-label-1> | <model-label-2> | ... | WERR(s)
  Row 3  : OpenML | A        | B               | C               | ... | A->B, A->C, ...
  Row 4-27 : ML datasets with per-language avg rows mixed in
  Row 28 : avg (ML numeric mean of available language means)
  Row 29 : OpenLong column header
  Row 30-32 : grouped OpenLong datasets (earnings21, earnings22, coraal (pooled))
  Row 33 : avg (legacy OpenLong mean with pooled CORAAL, separate from English/ML)
  Row 34 : OpenExt column header
  Row 35-40 : expansion datasets with per-language avg rows (zh, vi)
  Row 41 : avg (OpenExt numeric mean of available language means)
  Row 42 : OpenML-LB column header (open_asr_leaderboard metric, `lb_p_err`)
  Row 43- : `<ds> (LB)` rows with a `<lang> avg (LB)` row after each of the 11
            open_asr_leaderboard multilingual languages (de/es/fr/hi/hy/it/nl/pt/ur/vi/zh),
            `avg (LB)` (mean of the available language means) and `languages (LB)` (coverage)
  Column(s) after the last model column: WERR = 1 - <model>/Baseline for each model column.
Workbooks written before 2026-12-17 (sheet `openasr`) have an OpenEN block in rows 3-13
(nine English datasets including LibriSpeech, and their mean) above the same sections; they are
still read for --extend-xlsx, and their LibriSpeech values are dropped.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from openpyxl import Workbook, load_workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

# Row-highlight colors.
HEADER_FILL = PatternFill(start_color="FFD9E1F2", end_color="FFD9E1F2", fill_type="solid")  # light blue
LANG_AVG_FILL = PatternFill(start_color="FFFFF2CC", end_color="FFFFF2CC", fill_type="solid")  # light yellow
OVERALL_AVG_FILL = PatternFill(start_color="FFE2EFDA", end_color="FFE2EFDA", fill_type="solid")  # light green

# ---------------------------------------------------------------------------
# Fixed schemas
# ---------------------------------------------------------------------------

# Former nine-dataset English block (rows 4-12 of the "openasr" sheet before 2026-12-17);
# used only to read old workbooks. The report lists EN-LB7 only.
OPENASR_DATASETS: List[str] = [
    "ami_clean",
    "earnings22-cleaned-aa-chunked",
    "gigaspeech_clean",
    "librispeech-clean",
    "librispeech-other",
    "monsoon_en_in",
    "spgispeech_clean",
    "voxpopuli-cleaned-aa",
    "urgent2024",
]

# open_asr_leaderboard@7696cace21 public short-form average (normalizer/eval_utils.py
# FAMILY_CONFIGS "public"): the English datasets of the report (LibriSpeech is not reported).
OPENASR_AVG_DATASETS: List[str] = [
    "ami_clean",
    "earnings22-cleaned-aa-chunked",
    "gigaspeech_clean",
    "monsoon_en_in",
    "spgispeech_clean",
    "voxpopuli-cleaned-aa",
    "urgent2024",
]

# Legacy OpenLong rows in the appendix: CORAAL is the pooled WER over all 271 recordings.
OPENLONG_DATASETS: List[str] = [
    "earnings21",
    "earnings22",
    "coraal_pooled",
]

# LF (long-form) main table, matching open_asr_leaderboard long-form (normalizer/eval_utils.py
# longform_averages): CORAAL is the macro WER, the unweighted mean of the eight subset WERs
# (each pooled within its subset); LF avg is the mean of Earnings21, Earnings22 and CORAAL.
CORAAL_SUBSETS: list[str] = ["ATL", "DCA", "DCB", "DTA", "LES", "PRV", "ROC", "VLD"]
CORAAL_SUBSET_KEYS: list[str] = [f"coraal_{subset}" for subset in CORAAL_SUBSETS]
CORAAL_MACRO = "coraal"
CORAAL_POOLED = "coraal_pooled"
OPENLONG_LABELS = {"earnings21": "earnings21", "earnings22": "earnings22", CORAAL_POOLED: "coraal (pooled)"}
ROW_LABEL_KEYS = {label: key for key, label in OPENLONG_LABELS.items()}
LF_DATASETS: list[str] = ["earnings21", "earnings22", CORAAL_MACRO]
LF_NOTE = (
    "LF input: Smart VAD segments of at most 30 s (openlong_seg_verb_langhint_zip.yaml), decoded "
    "separately, joined in seg_start order and scored against the full-recording reference. The "
    "open_asr_leaderboard audio LLMs instead cut fixed 30 s chunks from time 0; data, references, "
    "normalizer, kaldialign scoring, CORAAL macro and the three-set mean are the same."
)

# Ordered: list of (language_code, [datasets in that language]).
OPENASR_ML_GROUPS: List[Tuple[str, List[str]]] = [
    ("de", ["de_fleurs", "de_mcv"]),
    ("es", ["es_fleurs", "es_mcv", "es_mls"]),
    ("fr", ["fr_fleurs", "fr_mcv", "fr_mls"]),
    ("hi", ["monsoon_hi_in"]),
    ("it", ["it_fleurs", "it_mcv", "it_mls"]),
    ("nl", ["nl_fleurs", "nl_mcv", "nl_mls"]),
    ("pt", ["pt_fleurs", "pt_mls"]),
]

# Chinese/Vietnamese sources in openasr_ml_expansion_verb_langhint_zip.yaml; zh uses CER.
OPENEXT_GROUPS: List[Tuple[str, List[str]]] = [
    ("zh", ["zh_fleurs", "zh_aishell1"]),
    ("vi", ["vi_fleurs", "vi_mcv"]),
]

# Leaderboard-metric OpenML (`val-core/<ds>/lb_p_err`, scorer val_openasr_ml_lb). Each
# language averages its datasets; `avg (LB)` averages the language means over all 11
# languages of the open_asr_leaderboard multilingual Average ER. zh is CER. hi uses
# Monsoon only (the leaderboard's hi has one more dataset that we do not evaluate).
LB_PREFIX = "lb:"
OPENML_LB_GROUPS: List[Tuple[str, List[str]]] = [
    ("de", ["de_fleurs", "de_mcv"]),
    ("es", ["es_fleurs", "es_mcv", "es_mls"]),
    ("fr", ["fr_fleurs", "fr_mcv", "fr_mls"]),
    ("hi", ["monsoon_hi_in"]),
    ("hy", ["hy_fleurs", "hy_mcv"]),
    ("it", ["it_fleurs", "it_mcv", "it_mls"]),
    ("nl", ["nl_fleurs", "nl_mcv", "nl_mls"]),
    ("pt", ["pt_fleurs", "pt_mls"]),
    ("ur", ["ur_fleurs"]),
    ("vi", ["vi_fleurs", "vi_mcv"]),
    ("zh", ["zh_fleurs", "zh_aishell1"]),
]
# Former ML-LB definition (8 languages; zh/hi/ur listed after `avg (LB)`). Kept to read
# workbooks written with that layout and as a reference row on the headline sheet.
OPENML_LB_V1_GROUPS: list[tuple[str, list[str]]] = [
    (lang, datasets) for lang, datasets in OPENML_LB_GROUPS if lang not in {"zh", "hi", "ur"}
]
OPENML_LB_V1_SEPARATE: list[tuple[str, list[str]]] = [
    (lang, datasets) for lang in ("zh", "hi", "ur") for name, datasets in OPENML_LB_GROUPS if name == lang
]
# Leaderboard-only datasets, which have result paths but no legacy rows.
LB_ONLY_DATASETS: List[str] = ["hy_fleurs", "hy_mcv", "ur_fleurs"]

BASELINE_LABEL = "r2611v1"
# User-supplied "2611 s2 / shadow" percentages (2026-11-09), as fractions.
# Missing r2611v1 scores stay absent; do not inherit older baseline values.
BASELINE_METRICS: Dict[str, float] = {
    # OpenASR. User confirmed the supplied spgispeech score is cleaned.
    "ami_clean": 0.0668,
    "earnings22-cleaned-aa-chunked": 0.0526,
    "gigaspeech_clean": 0.0736,
    "monsoon_en_in": 0.0303,
    "spgispeech_clean": 0.0210,
    "voxpopuli-cleaned-aa": 0.0149,
    "urgent2024": 0.0985,
    # OpenASR_ML
    "de_fleurs": 0.0257,
    "de_mcv": 0.0192,
    "es_fleurs": 0.0260,
    "es_mcv": 0.0219,
    "es_mls": 0.0264,
    "fr_fleurs": 0.0343,
    "fr_mcv": 0.0419,
    "fr_mls": 0.0237,
    "monsoon_hi_in": 0.0861,
    "it_fleurs": 0.0146,
    "it_mcv": 0.0182,
    "it_mls": 0.0404,
    "nl_fleurs": 0.0401,
    "nl_mcv": 0.0168,
    "nl_mls": 0.0382,
    "pt_fleurs": 0.0318,
    "pt_mls": 0.0575,
    # LF. The supplied coraal_avg is the CORAAL macro (mean of the 8 subsets), confirmed 2026-12-17;
    # r2611v1 has no pooled CORAAL score.
    "earnings21": 0.0921,
    "earnings22": 0.1005,
    "coraal": 0.1302,
    # OpenExt: user-supplied percentages (2026-11-12). French expansion rows are excluded.
    "zh_fleurs": 0.0297,
    "zh_aishell1": 0.0845,
    "vi_fleurs": 0.0419,
    "vi_mcv": 0.0812,
}

# Supplied scores outside the current canonical workbook dataset schema.
# Retain exact identities; these do not enter canonical averages or WERR.
BASELINE_SUPPLEMENTARY_METRICS: Dict[str, float] = {
    "hy_fleurs": 0.0638,
    "hy_mcv": 0.1190,
}

WER_LINE_RE = re.compile(
    r"val-(?P<namespace>core|aux)/(?P<dataset>[a-zA-Z0-9_-]+)/(?P<metric>lb_p_err|macro_p_err|p_err)/mean@1"
    r"\s*[:=]\s*(?P<value>[0-9.eE+-]+)"
)

ML_ALIASES = {
    f"{corpus}_{lang}": dataset
    for lang, datasets in OPENASR_ML_GROUPS + OPENEXT_GROUPS + OPENML_LB_GROUPS
    for dataset in datasets
    for prefix, separator, corpus in [dataset.partition("_")]
    if separator and prefix == lang
}


ENGLISH_ALIASES = {
    "ls_clean": "librispeech-clean",
    "ls_other": "librispeech-other",
    "earnings22-cleaned-aa": "earnings22-cleaned-aa-chunked",
}


def dataset_key(name: str) -> str:
    if name.startswith(LB_PREFIX):
        return LB_PREFIX + dataset_key(name[len(LB_PREFIX):])
    return ENGLISH_ALIASES.get(name, ML_ALIASES.get(name, name))


def canonical_mapping(data: dict) -> dict:
    """Normalize report names without silently discarding conflicting inputs."""
    result = {}
    for name, value in data.items():
        key = dataset_key(name)
        if key in result and result[key] != value:
            raise ValueError(f"Conflicting inputs for canonical dataset {key!r}")
        result[key] = value
    return result


# Dataset-keyed metric JSON (--metrics/--baseline). Schema 2 (2026-12-17) defines bare
# "coraal" as the CORAAL macro; older JSON stored the pooled CORAAL WER under that name.
METRICS_JSON_SCHEMA = 2
CORAAL_JSON_NAMES = {"coraal_macro": CORAAL_MACRO, "coraal_pooled": "coraal_pooled"}


def load_metrics_json(path: Path) -> dict[str, float]:
    """Read a dataset-keyed metric JSON, refusing an ambiguous bare ``coraal``.

    ``coraal_macro`` and ``coraal_pooled`` are always explicit. A bare ``coraal`` key is
    accepted as the macro only with ``"schema_version": 2``; without it the file may be an
    old JSON whose ``coraal`` is pooled, so it is rejected instead of guessed.
    """
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object mapping datasets to fractions")
    version = data.pop("schema_version", None)
    if version not in (None, METRICS_JSON_SCHEMA):
        raise ValueError(f"{path}: unsupported schema_version {version!r} (expected {METRICS_JSON_SCHEMA})")
    if "coraal" in data and version is None:
        raise ValueError(
            f"{path}: bare 'coraal' is ambiguous (older JSON stored the pooled CORAAL WER under it); "
            "rename it to 'coraal_macro' or 'coraal_pooled', or set \"schema_version\": 2 if it is the macro"
        )
    if "coraal" in data and "coraal_macro" in data and data["coraal"] != data["coraal_macro"]:
        raise ValueError(f"{path}: conflicting 'coraal' and 'coraal_macro'")
    metrics = {CORAAL_JSON_NAMES.get(name, name): float(value) for name, value in data.items()}
    return canonical_mapping(metrics)


def parse_wer_lines(text: str) -> dict[str, float]:
    """Extract p_err, preferring core aggregates when both namespaces exist.

    CORAAL: ``val-core/coraal/p_err`` is the pooled WER (``coraal_pooled``) and
    ``val-core/coraal/macro_p_err`` the macro (``coraal``); the scorer logs the macro only
    when all eight subsets are scored and every row has a known subset id, so without it
    CORAAL stays missing in LF. Subsets come from ``val-aux/coraal_<SUBSET>/p_err``.
    ``val-core/openlong/macro_p_err`` is only checked against the LF mean recomputed here.
    """
    out: dict[str, float] = {}
    core_keys = set()
    coraal: dict[str, float] = {}
    coraal_core = set()
    openlong = None
    for m in WER_LINE_RE.finditer(text):
        try:
            value = float(m.group("value"))
        except ValueError:
            continue
        metric = m.group("metric")
        key = dataset_key(m.group("dataset"))
        if key == "coraal":
            if m.group("namespace") == "core" or metric not in coraal_core:
                coraal[metric] = value
                if m.group("namespace") == "core":
                    coraal_core.add(metric)
            continue
        if key == "openlong":
            if metric == "macro_p_err" and m.group("namespace") == "core":
                openlong = value
            continue  # the LF mean is recomputed from its datasets
        if metric == "macro_p_err":
            continue
        if metric == "lb_p_err":
            key = LB_PREFIX + key
        if m.group("namespace") == "aux" and key in core_keys:
            continue
        out[key] = value
        if m.group("namespace") == "core":
            core_keys.add(key)
    if "macro_p_err" in coraal:
        out[CORAAL_MACRO] = coraal["macro_p_err"]
    if "p_err" in coraal:
        out[CORAAL_POOLED] = coraal["p_err"]
    if openlong is not None and all(ds in out for ds in LF_DATASETS):
        mean = sum(out[ds] for ds in LF_DATASETS) / len(LF_DATASETS)
        if not math.isclose(openlong, mean, rel_tol=1e-6, abs_tol=1e-9):
            print(
                f"[warn] logged openlong/macro_p_err {openlong} differs from the recomputed LF mean {mean}; "
                "the log may mix validation steps",
                file=sys.stderr,
            )
    return out


def fetch_ray_logs(node: str, job_id: str) -> str:
    # brix ssh joins trailing args by space, so wrap the remote command in a single
    # pre-quoted string to preserve `bash -l -c "..."` argument boundaries.
    remote = f"bash -l -c 'ray job logs {job_id} 2>&1'"
    cmd = ["brix", "ssh", node, "--", remote]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        print(
            f"[warn] ray job logs failed for {node}/{job_id} (rc={proc.returncode}):\n"
            f"{proc.stderr[-500:]}",
            file=sys.stderr,
        )
    return proc.stdout


def load_metrics(args: argparse.Namespace) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    if args.metrics:
        metrics.update(load_metrics_json(Path(args.metrics)))
    if args.from_text:
        for text_path in args.from_text:
            metrics.update(parse_wer_lines(Path(text_path).read_text()))
    if args.from_ray:
        for node, job_id in args.from_ray:
            metrics.update(parse_wer_lines(fetch_ray_logs(node, job_id)))
    return metrics


# Former OpenEN block of the appendix (sheet "openasr" before 2026-12-17): rows 3-13 with the
# nine English datasets in rows 4-12 and their mean in row 13. Kept only to read old workbooks;
# English sets now live in the EN-LB7 sheet and LibriSpeech is no longer reported.
OPENASR_START = 4  # former row of the first OpenASR dataset
OPENASR_END = OPENASR_START + len(OPENASR_DATASETS) - 1  # 12
OPENASR_AVG = OPENASR_END + 1  # 13
LEGACY_EN_ROWS = OPENASR_AVG - 2  # rows 3-13 that the appendix no longer has

ML_HEADER = 3  # appendix starts with OpenML (row 2 holds the model labels)
ML_START = ML_HEADER + 1
OPENLONG_HEADER = ML_START + sum(len(datasets) + 1 for _, datasets in OPENASR_ML_GROUPS) + 1
OPENLONG_START = OPENLONG_HEADER + 1
OPENLONG_AVG = OPENLONG_START + len(OPENLONG_DATASETS)
OPENEXT_HEADER = OPENLONG_AVG + 1
OPENEXT_START = OPENEXT_HEADER + 1
OPENEXT_AVG = OPENEXT_START + sum(len(datasets) + 1 for _, datasets in OPENEXT_GROUPS)
OPENML_LB_HEADER = OPENEXT_AVG + 1
OPENML_LB_START = OPENML_LB_HEADER + 1
OPENML_LB_AVG = OPENML_LB_START + sum(len(datasets) + 1 for _, datasets in OPENML_LB_GROUPS)
OPENML_LB_COVERAGE = OPENML_LB_AVG + 1  # "languages (LB)": n/11 per model column
LAST_ROW = OPENML_LB_COVERAGE

MODEL_INFO_FIELDS = [
    ("model_path", "Model path"),
    ("config", "Config"),
    ("node", "Node"),
    ("ray_job_id", "Ray job ID"),
    ("wandb_url", "W&B URL"),
    ("code_snapshot", "Code snapshot"),
    # Evaluation data/scoring version, e.g. "VoxPopuli full 628; ML lb_p_err @7696cace21".
    ("scoring_version", "Scoring/data version"),
]
MODEL_INFO_HEADER = ["Model", *[title for _, title in MODEL_INFO_FIELDS]]
DATASET_RESULTS_HEADER = ["Model", "Dataset", "Result filepath"]
# Workbooks written before the scoring/data version column.
LEGACY_MODEL_INFO_HEADER = MODEL_INFO_HEADER[:-1]


def _load_string_mapping(path: Path) -> Dict[str, str]:
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in data.items()):
        raise ValueError(f"{path}: expected a JSON object mapping strings to strings")
    return data


# Headline sheet: the three main-table averages first, legacy summaries below them.
# (label, definition, groups) where groups feed _mean_error (mean of group means);
# groups=None marks a section row.
LF_GROUPS: list[list[str]] = [[ds] for ds in LF_DATASETS]
HEADLINE_ROWS: list[tuple[str, str, Optional[list[list[str]]]]] = [
    ("EN-LB7 avg", "Headline. Mean of the 7 open_asr_leaderboard public English sets (no LibriSpeech).",
     [[ds] for ds in OPENASR_AVG_DATASETS]),
    (
        "ML-LB avg",
        "Headline. lb_p_err: mean of the 11 open_asr_leaderboard multilingual language means "
        "(de/es/fr/hi/hy/it/nl/pt/ur/vi/zh); zh is CER; hi is monsoon_hi_in only (the leaderboard's hi has "
        "one more dataset). Languages without data are skipped.",
        [[LB_PREFIX + ds for ds in datasets] for _, datasets in OPENML_LB_GROUPS],
    ),
    (
        "LF avg",
        "Headline. Long-form: mean of earnings21, earnings22 and CORAAL macro (mean of the 8 subset WERs "
        "ATL/DCA/DCB/DTA/LES/PRV/ROC/VLD), as open_asr_leaderboard long-form. Pooled CORAAL is never "
        "substituted. Smart VAD segmentation (see the LF sheet note).",
        LF_GROUPS,
    ),
    ("Legacy (appendix)", "Former definitions, kept for comparison with older reports.", None),
    (
        "OpenML avg (legacy)",
        "Legacy. p_err: mean of de/es/fr/hi/it/nl/pt language means.",
        [datasets for _, datasets in OPENASR_ML_GROUPS],
    ),
    (
        "ML-LB avg (old, 8 langs)",
        "Former ML-LB definition. lb_p_err: mean of de/es/fr/hy/it/nl/pt/vi language means; zh/hi/ur excluded.",
        [[LB_PREFIX + ds for ds in datasets] for _, datasets in OPENML_LB_V1_GROUPS],
    ),
    (
        "OpenExt avg (legacy)",
        "Legacy. Mean of the zh (CER) and vi language means (legacy scorers).",
        [datasets for _, datasets in OPENEXT_GROUPS],
    ),
    (
        "LF avg (legacy, pooled CORAAL)",
        "Legacy. Mean of earnings21, earnings22 and pooled CORAAL.",
        [[ds] for ds in OPENLONG_DATASETS],
    ),
]
HEADLINE_LB_ROWS = 3  # first rows are the leaderboard-metric headline


def _lb_coverage(metrics: dict[str, float]) -> str:
    covered = sum(any(LB_PREFIX + ds in metrics for ds in datasets) for _, datasets in OPENML_LB_GROUPS)
    return f"{covered}/{len(OPENML_LB_GROUPS)}"


def _lf_coverage(metrics: dict[str, float]) -> str:
    covered = sum(ds in metrics for ds in LF_DATASETS)
    text = f"{covered}/{len(LF_DATASETS)}"
    if CORAAL_MACRO not in metrics:
        missing = [s for s, key in zip(CORAAL_SUBSETS, CORAAL_SUBSET_KEYS, strict=True) if key not in metrics]
        text += " (CORAAL macro missing"
        if 0 < len(missing) < len(CORAAL_SUBSETS):
            text += ": no " + ", ".join(missing)
        text += ")"
    return text


def coraal_macro(metrics: dict[str, float]) -> float | None:
    """The explicitly supplied CORAAL macro WER (``coraal``), or None; never derived, never pooled.

    The macro is never rebuilt from the eight subset columns: the scorer withholds it when a
    row has an unknown subset id or a subset has no reference words, and a log or old JSON
    can still carry eight subset values in that case. When all eight subsets are present, a
    supplied macro must equal their unweighted mean (catching a pooled value passed as
    ``coraal``).
    """
    supplied = metrics.get(CORAAL_MACRO)
    if supplied is None or not all(key in metrics for key in CORAAL_SUBSET_KEYS):
        return supplied
    value = sum(metrics[key] for key in CORAAL_SUBSET_KEYS) / len(CORAAL_SUBSET_KEYS)
    if not math.isclose(supplied, value, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(
            f"coraal (CORAAL macro) {supplied} differs from the mean of its eight subsets {value}; "
            "pass the pooled CORAAL WER as coraal_pooled"
        )
    return supplied


def _style_werr_columns(ws, werr_cols: list[int], first_row: int, last_row: int) -> None:
    for wc in werr_cols:
        letter = get_column_letter(wc)
        ws.conditional_formatting.add(
            f"{letter}{first_row}:{letter}{last_row}",
            ColorScaleRule(
                start_type="num",
                start_value=-1,
                start_color="FFF8696B",
                mid_type="num",
                mid_value=0,
                mid_color="FFFFFFFF",
                end_type="num",
                end_value=1,
                end_color="FF63BE7B",
            ),
        )


def _write_id_rows(ws, columns, model_cols, werr_cols, first_label: str, second_label: str) -> None:
    bold = Font(bold=True)
    ws.cell(1, 1, first_label).font = bold
    ws.cell(2, 1, second_label).font = bold
    for i, (label, _) in enumerate(columns):
        ws.cell(1, model_cols[i], label).font = bold
        ws.cell(2, model_cols[i], chr(ord("A") + i)).font = bold
    for j, wc in enumerate(werr_cols):
        ws.cell(1, wc, "WERR").font = bold
        ws.cell(2, wc, f"A->{chr(ord('A') + 1 + j)}").font = bold


def _write_headline_sheet(wb, columns) -> None:
    """First sheet: EN-LB7, ML-LB and LF headlines with legacy summaries below them."""
    ws = wb.create_sheet("headline", 0)
    n_models = len(columns)
    model_cols = list(range(2, 2 + n_models))
    werr_cols = list(range(2 + n_models, 1 + 2 * n_models))
    def_col = 1 + 2 * n_models
    _write_id_rows(ws, columns, model_cols, werr_cols, "Metric", "Headline")
    ws.cell(1, def_col, "Definition").font = Font(bold=True)
    for k, (label, definition, groups) in enumerate(HEADLINE_ROWS):
        r = 3 + k
        ws.cell(r, 1, label).font = Font(bold=k < HEADLINE_LB_ROWS or groups is None)
        ws.cell(r, def_col, definition)
        if groups is None:
            for c in range(1, def_col + 1):
                ws.cell(r, c).fill = HEADER_FILL
            continue
        for i, (_, metrics) in enumerate(columns):
            avg = _mean_error(metrics, groups)
            if avg is not None:
                ws.cell(r, model_cols[i], float(avg)).font = Font(bold=k < HEADLINE_LB_ROWS)
        for j, wc in enumerate(werr_cols):
            _write_average_werr(ws.cell(r, wc), groups, columns[0][1], columns[1 + j][1])
        if label == "ML-LB avg":
            ws.cell(r, def_col).value += (
                " Languages covered: " + "; ".join(f"{name} {_lb_coverage(metrics)}" for name, metrics in columns) + "."
            )
        if label == "LF avg":
            ws.cell(r, def_col).value += (
                " Datasets covered: " + "; ".join(f"{name} {_lf_coverage(metrics)}" for name, metrics in columns) + "."
            )
        for c in model_cols + werr_cols:
            ws.cell(r, c).number_format = "0.00%"
            ws.cell(r, c).alignment = Alignment(horizontal="center", vertical="center")
    last = 2 + len(HEADLINE_ROWS)
    for r in (1, 2):
        for c in range(1, def_col + 1):
            ws.cell(r, c).fill = HEADER_FILL
    for r in range(3, 3 + HEADLINE_LB_ROWS):
        for c in [1] + model_cols + werr_cols:
            ws.cell(r, c).fill = OVERALL_AVG_FILL
    _style_werr_columns(ws, werr_cols, 3, last)
    ws.column_dimensions["A"].width = 30
    for c in model_cols + werr_cols:
        ws.column_dimensions[get_column_letter(c)].width = 18
    ws.column_dimensions[get_column_letter(def_col)].width = 80
    wb.active = 0


# Main tables. Row specs (kind, label, payload):
#   "data":  payload is a metric key; per-dataset WERR is an Excel formula.
#   "group": payload is a list of groups (mean of group means), with numeric matched-coverage WERR;
#            styled as a language/group mean ("total" styles an overall average).
#   "coverage": payload is a function of a column's metrics returning a text cell.
#   "note": label is a free-text note below the table.
def main_table_specs() -> list[tuple[str, str, list[tuple]]]:
    """(sheet title, section title, row specs) for the EN-LB7, ML-LB and LF main tables."""
    en = [("data", ds, ds) for ds in OPENASR_AVG_DATASETS]
    en.append(("total", "avg (EN-LB7)", [[ds] for ds in OPENASR_AVG_DATASETS]))
    en.append(
        (
            "note",
            "WER. Mean of the 7 open_asr_leaderboard public English sets; VoxPopuli is the full "
            "628-utterance version. LibriSpeech is not reported.",
            None,
        )
    )
    ml: list[tuple] = []
    for lang, datasets in OPENML_LB_GROUPS:
        keys = [LB_PREFIX + ds for ds in datasets]
        ml.extend(("data", ds, key) for ds, key in zip(datasets, keys, strict=True))
        ml.append(("group", f"{lang} avg", [keys]))
    ml.append(
        ("total", "avg (ML-LB, 11 langs)", [[LB_PREFIX + ds for ds in datasets] for _, datasets in OPENML_LB_GROUPS])
    )
    ml.append(("coverage", "languages", _lb_coverage))
    ml.append(
        (
            "note",
            "lb_p_err (scorer val_openasr_ml_lb, open_asr_leaderboard@7696cace21 normalizer and "
            "compound merge). Each language averages its datasets; the average is the mean of the 11 "
            "language means. zh is CER; hi is monsoon_hi_in only; hy and ur have no legacy scorer.",
            None,
        )
    )
    lf: list[tuple] = [("data", "earnings21", "earnings21"), ("data", "earnings22", "earnings22")]
    lf.extend(("data", key, key) for key in CORAAL_SUBSET_KEYS)
    lf.append(("group", "coraal (macro)", [[CORAAL_MACRO]]))
    lf.append(("total", "avg (LF)", LF_GROUPS))
    lf.append(("coverage", "datasets", _lf_coverage))
    lf.append(
        (
            "note",
            "WER. CORAAL (macro) is the mean of the 8 subset WERs, each pooled within its subset; "
            "it is left blank when a subset is missing and never replaced by the pooled CORAAL WER, "
            "which is in the appendix. avg (LF) is the mean of earnings21, earnings22 and CORAAL (macro).",
            None,
        )
    )
    lf.append(("note", LF_NOTE, None))
    return [
        ("EN-LB7", "EN-LB7 (WER)", en),
        ("ML-LB", "ML-LB (lb_p_err)", ml),
        ("LF", "LF (WER)", lf),
    ]


def appendix_table_specs() -> list[tuple[str, str, list[tuple]]]:
    """Row specs of the legacy appendix sections, for renderers (same shape as main_table_specs)."""
    ml: list[tuple] = []
    for lang, datasets in OPENASR_ML_GROUPS:
        ml.extend(("data", ds, ds) for ds in datasets)
        ml.append(("group", f"{lang} avg", [datasets]))
    ml.append(("total", "avg (OpenML legacy)", [datasets for _, datasets in OPENASR_ML_GROUPS]))
    long = [("data", OPENLONG_LABELS[ds], ds) for ds in OPENLONG_DATASETS]
    long.append(("total", "avg (pooled CORAAL)", [[ds] for ds in OPENLONG_DATASETS]))
    ext: list[tuple] = []
    for lang, datasets in OPENEXT_GROUPS:
        ext.extend(("data", ds, ds) for ds in datasets)
        ext.append(("group", f"{lang} avg", [datasets]))
    ext.append(("total", "avg (OpenExt)", [datasets for _, datasets in OPENEXT_GROUPS]))
    return [
        ("OpenML", "OpenML legacy (p_err, val_openasr_ml)", ml),
        ("OpenLong", "OpenLong legacy, pooled CORAAL (WER)", long),
        ("OpenExt", "OpenExt legacy (zh CER, vi WER)", ext),
    ]


def _write_main_table(wb, title: str, section: str, specs: list[tuple], columns, index: int) -> None:
    ws = wb.create_sheet(title, index)
    n_models = len(columns)
    model_cols = list(range(2, 2 + n_models))
    werr_cols = list(range(2 + n_models, 1 + 2 * n_models))
    all_cols = [1] + model_cols + werr_cols
    _write_id_rows(ws, columns, model_cols, werr_cols, "Dataset", section)
    bold = Font(bold=True)
    center = Alignment(horizontal="center", vertical="center")
    r = 3
    last_table_row = 2
    for kind, label, payload in specs:
        if kind == "note":
            r += r == last_table_row + 1  # one blank row between the table and its notes
            ws.cell(r, 1, label)
            r += 1
            continue
        ws.cell(r, 1, label)
        if kind == "data":
            for i, (_, metrics) in enumerate(columns):
                if payload in metrics:
                    ws.cell(r, model_cols[i], float(metrics[payload]))
            for j, wc in enumerate(werr_cols):
                _write_dataset_werr(ws, r, wc, model_cols[0], model_cols[1 + j])
        elif kind in ("group", "total"):
            ws.cell(r, 1).font = bold
            for i, (_, metrics) in enumerate(columns):
                avg = _mean_error(metrics, payload)
                if avg is not None:
                    ws.cell(r, model_cols[i], float(avg)).font = bold
            for j, wc in enumerate(werr_cols):
                _write_average_werr(ws.cell(r, wc), payload, columns[0][1], columns[1 + j][1])
            fill = LANG_AVG_FILL if kind == "group" else OVERALL_AVG_FILL
            for c in all_cols:
                ws.cell(r, c).fill = fill
        elif kind == "coverage":
            for i, (_, metrics) in enumerate(columns):
                ws.cell(r, model_cols[i], payload(metrics))
        if kind != "coverage":
            for c in model_cols + werr_cols:
                ws.cell(r, c).number_format = "0.00%"
        for c in model_cols + werr_cols:
            ws.cell(r, c).alignment = center
        last_table_row = r
        r += 1
    for row in (1, 2):
        for c in all_cols:
            ws.cell(row, c).fill = HEADER_FILL
    _style_werr_columns(ws, werr_cols, 3, last_table_row)
    ws.freeze_panes = "B3"
    ws.column_dimensions["A"].width = 24
    for c in model_cols + werr_cols:
        ws.column_dimensions[get_column_letter(c)].width = 18


def read_main_tables(path: Path) -> list[tuple[str, dict[str, float]]]:
    """Metrics from the EN-LB7/ML-LB/LF sheets by row label (data rows and CORAAL macro)."""
    wb = load_workbook(path, data_only=True)
    try:
        labels: list[str] = []
        metrics: list[dict[str, float]] = []
        for title, _, specs in main_table_specs():
            if title not in wb.sheetnames:
                continue
            ws = wb[title]
            if not labels:
                for c in range(2, ws.max_column + 1):
                    if not (isinstance(ws.cell(2, c).value, str) and len(ws.cell(2, c).value) == 1):
                        break
                    labels.append(str(ws.cell(1, c).value))
                metrics = [{} for _ in labels]
            keys = {label: payload for kind, label, payload in specs if kind == "data"}
            keys["coraal (macro)"] = CORAAL_MACRO
            for r in range(3, ws.max_row + 1):
                key = keys.get(ws.cell(r, 1).value)
                if key is None:
                    continue
                for i in range(len(labels)):
                    value = ws.cell(r, 2 + i).value
                    if isinstance(value, int | float):
                        metrics[i][key] = float(value)
        return list(zip(labels, metrics, strict=True))
    finally:
        wb.close()


def _write_metadata_sheets(wb, columns, model_info, dataset_results) -> None:
    unknown_models = (set(model_info) | set(dataset_results)) - {label for label, _ in columns}
    if unknown_models:
        raise ValueError(f"Metadata references unknown models: {sorted(unknown_models)}")
    info_sheet = wb.create_sheet("model_info")
    results_sheet = wb.create_sheet("dataset_results")
    info_sheet.append(MODEL_INFO_HEADER)
    results_sheet.append(DATASET_RESULTS_HEADER)
    datasets = (
        OPENASR_AVG_DATASETS
        + [ds for _, group in OPENASR_ML_GROUPS for ds in group]
        + LF_DATASETS
        + [ds for _, group in OPENEXT_GROUPS for ds in group]
        + LB_ONLY_DATASETS
    )
    for label, _ in columns:
        info = model_info.get(label, {})
        unknown = set(info) - {key for key, _ in MODEL_INFO_FIELDS}
        if unknown:
            raise ValueError(f"{label}: unknown model information fields: {sorted(unknown)}")
        results = dataset_results.get(label, {})
        unknown = set(results) - set(datasets)
        if unknown:
            raise ValueError(f"{label}: unknown dataset result names: {sorted(unknown)}")
        info_sheet.append([label, *[info.get(key) for key, _ in MODEL_INFO_FIELDS]])
        for dataset in datasets:
            results_sheet.append([label, dataset, results.get(dataset)])
    for sheet in (info_sheet, results_sheet):
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.font = Font(bold=True)
            cell.fill = HEADER_FILL
        for row in sheet:
            for cell in row:
                if isinstance(cell.value, str):
                    cell.data_type = "s"
                cell.alignment = Alignment(horizontal="center", vertical="center")
        for column in sheet.columns:
            width = min(90, max(18, max(len(str(cell.value or "")) for cell in column) + 2))
            sheet.column_dimensions[get_column_letter(column[0].column)].width = width


def read_existing_metadata(path: Path) -> Tuple[Dict[str, Dict[str, str]], Dict[str, Dict[str, str]]]:
    info: Dict[str, Dict[str, str]] = {}
    results: Dict[str, Dict[str, str]] = {}
    wb = load_workbook(path, data_only=True)
    try:
        for name, headers in (
            ("model_info", (MODEL_INFO_HEADER, LEGACY_MODEL_INFO_HEADER)),
            ("dataset_results", (DATASET_RESULTS_HEADER,)),
        ):
            if name in wb.sheetnames and [cell.value for cell in wb[name][1]] not in [list(h) for h in headers]:
                raise ValueError(f"{path}: incompatible {name} header")
        if "model_info" in wb.sheetnames:
            for row in wb["model_info"].iter_rows(min_row=2, values_only=True):
                label, *values = row
                info[label] = {
                    key: value for (key, _), value in zip(MODEL_INFO_FIELDS, values) if value is not None
                }
        if "dataset_results" in wb.sheetnames:
            for label, dataset, result_path in wb["dataset_results"].iter_rows(min_row=2, values_only=True):
                if result_path is not None:
                    results.setdefault(label, {})[dataset] = result_path
    finally:
        wb.close()
    return info, results


def _lb_layout_rows(start: int, groups, separate) -> list[tuple[int, str]]:
    """(row, dataset) for an OpenML-LB section; ``separate`` groups follow `avg (LB)` (former layout)."""
    rows: list[tuple[int, str]] = []
    r = start
    for _, datasets in groups:
        rows.extend((r + k, ds) for k, ds in enumerate(datasets))
        r += len(datasets) + 1
    r += 1  # avg (LB)
    for _, datasets in separate:
        rows.extend((r + k, ds) for k, ds in enumerate(datasets))
        r += len(datasets) + (len(datasets) > 1)
    return rows


def _ml_layout() -> Tuple[List[Tuple[str, str]], int]:
    """Return ((row_kind, label), ...) starting at row ML_START and the ml-avg row.

    row_kind is 'data' for dataset rows or 'lang_avg' for per-language avg rows.
    """
    layout: List[Tuple[str, str]] = []
    for lang, datasets in OPENASR_ML_GROUPS:
        for ds in datasets:
            layout.append(("data", ds))
        layout.append(("lang_avg", f"{lang} avg"))
    return layout, ML_START + len(layout)  # ml avg row index


def _write_dataset_werr(ws, row: int, column: int, baseline_col: int, model_col: int) -> None:
    cell = ws.cell(row=row, column=column)
    baseline = ws.cell(row=row, column=baseline_col)
    model = ws.cell(row=row, column=model_col)
    if baseline.value is not None and model.value is not None and baseline.value > 0:
        cell.value = f"=1-{model.coordinate}/{baseline.coordinate}"


def _mean_error(metrics: Dict[str, float], groups: List[List[str]]) -> Optional[float]:
    means = []
    for datasets in groups:
        values = [metrics[ds] for ds in datasets if ds in metrics]
        if values:
            means.append(sum(values) / len(values))
    return sum(means) / len(means) if means else None


def _write_average_werr(
    cell, groups: List[List[str]], baseline: Dict[str, float], model: Dict[str, float]
) -> None:
    common = [[ds for ds in datasets if ds in baseline and ds in model] for datasets in groups]
    cell.font = Font(bold=True)
    baseline_mean = _mean_error(baseline, common)
    model_mean = _mean_error(model, common)
    if baseline_mean is not None and baseline_mean > 0 and model_mean is not None:
        cell.value = 1 - model_mean / baseline_mean


# Inputs the report no longer lists (still accepted and dropped). LibriSpeech clean/other
# were removed from the report and from the OpenEN evaluation suites on 2026-12-17.
RETIRED_DATASETS = frozenset(
    {
        "urgent2024_clean",
        "earnings22_cleaned_aa",
        "eslo_telephony_fr",
        "accueil_ubs_fr",
        "librispeech-clean",
        "librispeech-other",
    }
)


def build_workbook(
    columns: List[Tuple[str, Dict[str, float]]],
    out_path: Path,
    model_info: Optional[Dict[str, Dict[str, str]]] = None,
    dataset_results: Optional[Dict[str, Dict[str, str]]] = None,
) -> None:
    """``columns`` is a list of (label, metrics_dict). The first is the baseline (column B)."""

    # Retired dataset rows are excluded from report metrics and result-path metadata.
    columns = [
        (label, {ds: value for ds, value in metrics.items() if ds not in RETIRED_DATASETS})
        for label, metrics in columns
    ]
    if dataset_results is not None:
        dataset_results = {
            label: {ds: value for ds, value in results.items() if ds not in RETIRED_DATASETS}
            for label, results in dataset_results.items()
        }

    # LF uses only an explicitly supplied CORAAL macro, checked against its subsets.
    for _, metrics in columns:
        coraal_macro(metrics)

    labels = [label for label, _ in columns]
    if len(labels) != len(set(labels)):
        raise ValueError("Model labels must be unique to associate metadata unambiguously")
    for label, metrics in columns:
        for dataset, value in metrics.items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{label}/{dataset}: expected a finite, nonnegative error rate, got {value}")

    wb = Workbook()
    ws = wb.active
    ws.title = "appendix"

    n_models = len(columns)  # baseline + new model(s)
    model_cols = list(range(2, 2 + n_models))  # spreadsheet columns 2..(1+n_models)
    werr_cols = list(range(2 + n_models, 2 + 2 * n_models - 1 + 1))
    # WERR is computed relative to baseline (column B), so we make one WERR column per
    # non-baseline model column.
    werr_cols = list(range(2 + n_models, 2 + n_models + (n_models - 1)))

    bold = Font(bold=True)

    # Header row 2
    ws.cell(row=2, column=1, value="Header").font = bold
    ws.cell(row=2, column=2, value=columns[0][0]).font = bold
    for i, (label, _) in enumerate(columns[1:], start=0):
        ws.cell(row=2, column=3 + i, value=label).font = bold
    for j, mc in enumerate(model_cols[1:]):
        ws.cell(row=2, column=werr_cols[j], value="WERR").font = bold

    # ML header row 3 (the appendix has no English block; see the EN-LB7 sheet)
    ws.cell(row=ML_HEADER, column=1, value="OpenML").font = bold
    for i, mc in enumerate(model_cols):
        ws.cell(row=ML_HEADER, column=mc, value=chr(ord("A") + i)).font = bold
    for j, wc in enumerate(werr_cols):
        target_letter = chr(ord("A") + 1 + j)
        ws.cell(row=ML_HEADER, column=wc, value=f"A->{target_letter}").font = bold

    # ML datasets / per-language avg rows
    layout, ml_avg_row = _ml_layout()
    current_lang_start: Optional[int] = None
    for offset, (kind, label) in enumerate(layout):
        r = ML_START + offset
        ws.cell(row=r, column=1, value=label)
        if kind == "data":
            if current_lang_start is None:
                current_lang_start = r
            for i, (_, metrics) in enumerate(columns):
                v = metrics.get(label)
                if v is not None:
                    ws.cell(row=r, column=model_cols[i], value=float(v))
            for j, wc in enumerate(werr_cols):
                _write_dataset_werr(ws, r, wc, model_cols[0], model_cols[1 + j])
        else:  # lang_avg
            ws.cell(row=r, column=1).font = bold
            assert current_lang_start is not None
            # Datasets contributing to this language group.
            group_datasets = [
                lbl for k, lbl in layout[offset - (r - current_lang_start):offset] if k == "data"
            ]

            for i, (_, metrics) in enumerate(columns):
                avg = _mean_error(metrics, [group_datasets])

                if avg is not None:
                    ws.cell(row=r, column=model_cols[i], value=float(avg)).font = bold
            for j, wc in enumerate(werr_cols):
                _write_average_werr(ws.cell(r, wc), [group_datasets], columns[0][1], columns[1 + j][1])
            current_lang_start = None

    # Average unrounded language means so each represented language has equal weight.
    r = ml_avg_row
    ws.cell(row=r, column=1, value="avg").font = bold
    ml_groups = [datasets for _, datasets in OPENASR_ML_GROUPS]

    for i, (_, metrics) in enumerate(columns):
        avg = _mean_error(metrics, ml_groups)

        if avg is not None:
            ws.cell(row=r, column=model_cols[i], value=float(avg)).font = bold
    for j, wc in enumerate(werr_cols):
        _write_average_werr(ws.cell(r, wc), ml_groups, columns[0][1], columns[1 + j][1])

    ws.cell(row=OPENLONG_HEADER, column=1, value="OpenLong").font = bold
    for c in model_cols + werr_cols:
        ws.cell(row=OPENLONG_HEADER, column=c, value=ws.cell(row=3, column=c).value).font = bold
    for r, ds in enumerate(OPENLONG_DATASETS, start=OPENLONG_START):
        ws.cell(row=r, column=1, value=OPENLONG_LABELS[ds])
        for i, (_, metrics) in enumerate(columns):
            if ds in metrics:
                ws.cell(row=r, column=model_cols[i], value=float(metrics[ds]))
        for j, wc in enumerate(werr_cols):
            _write_dataset_werr(ws, r, wc, model_cols[0], model_cols[1 + j])
    ws.cell(row=OPENLONG_AVG, column=1, value="avg (pooled CORAAL)").font = bold
    for i, (_, metrics) in enumerate(columns):
        avg = _mean_error(metrics, [OPENLONG_DATASETS])
        if avg is not None:
            ws.cell(row=OPENLONG_AVG, column=model_cols[i], value=avg).font = bold
    for j, wc in enumerate(werr_cols):
        _write_average_werr(
            ws.cell(OPENLONG_AVG, wc), [OPENLONG_DATASETS], columns[0][1], columns[1 + j][1]
        )

    ws.cell(OPENEXT_HEADER, 1, "OpenExt").font = bold
    for c in model_cols + werr_cols:
        ws.cell(OPENEXT_HEADER, c, ws.cell(3, c).value).font = bold
    ext_lang_avg_rows = []
    r = OPENEXT_START
    for lang, datasets in OPENEXT_GROUPS:
        for ds in datasets:
            ws.cell(r, 1, ds)
            for i, (_, metrics) in enumerate(columns):
                if ds in metrics:
                    ws.cell(r, model_cols[i], float(metrics[ds]))
            for j, wc in enumerate(werr_cols):
                _write_dataset_werr(ws, r, wc, model_cols[0], model_cols[1 + j])
            r += 1
        ext_lang_avg_rows.append(r)
        ws.cell(r, 1, f"{lang} avg").font = bold
        for i, (_, metrics) in enumerate(columns):
            avg = _mean_error(metrics, [datasets])
            if avg is not None:
                ws.cell(r, model_cols[i], avg).font = bold
        for j, wc in enumerate(werr_cols):
            _write_average_werr(ws.cell(r, wc), [datasets], columns[0][1], columns[1 + j][1])
        r += 1
    ws.cell(OPENEXT_AVG, 1, "avg").font = bold
    ext_groups = [datasets for _, datasets in OPENEXT_GROUPS]
    for i, (_, metrics) in enumerate(columns):
        avg = _mean_error(metrics, ext_groups)
        if avg is not None:
            ws.cell(OPENEXT_AVG, model_cols[i], avg).font = bold
    for j, wc in enumerate(werr_cols):
        _write_average_werr(ws.cell(OPENEXT_AVG, wc), ext_groups, columns[0][1], columns[1 + j][1])

    # OpenML-LB: leaderboard-metric rows keyed "lb:<ds>" in the metric dicts.
    ws.cell(OPENML_LB_HEADER, 1, "OpenML-LB").font = bold
    for c in model_cols + werr_cols:
        ws.cell(OPENML_LB_HEADER, c, ws.cell(3, c).value).font = bold
    lb_lang_avg_rows = []

    def lb_group(r, lang, datasets):
        keys = [LB_PREFIX + ds for ds in datasets]
        for ds, key in zip(datasets, keys):
            ws.cell(r, 1, f"{ds} (LB)")
            for i, (_, metrics) in enumerate(columns):
                if key in metrics:
                    ws.cell(r, model_cols[i], float(metrics[key]))
            for j, wc in enumerate(werr_cols):
                _write_dataset_werr(ws, r, wc, model_cols[0], model_cols[1 + j])
            r += 1
        lb_lang_avg_rows.append(r)
        ws.cell(r, 1, f"{lang} avg (LB)").font = bold
        for i, (_, metrics) in enumerate(columns):
            avg = _mean_error(metrics, [keys])
            if avg is not None:
                ws.cell(r, model_cols[i], avg).font = bold
        for j, wc in enumerate(werr_cols):
            _write_average_werr(ws.cell(r, wc), [keys], columns[0][1], columns[1 + j][1])
        return r + 1

    r = OPENML_LB_START
    for lang, datasets in OPENML_LB_GROUPS:
        r = lb_group(r, lang, datasets)
    assert r == OPENML_LB_AVG
    ws.cell(OPENML_LB_AVG, 1, "avg (LB)").font = bold
    lb_groups = [[LB_PREFIX + ds for ds in datasets] for _, datasets in OPENML_LB_GROUPS]
    for i, (_, metrics) in enumerate(columns):
        avg = _mean_error(metrics, lb_groups)
        if avg is not None:
            ws.cell(OPENML_LB_AVG, model_cols[i], avg).font = bold
    for j, wc in enumerate(werr_cols):
        _write_average_werr(ws.cell(OPENML_LB_AVG, wc), lb_groups, columns[0][1], columns[1 + j][1])
    # Partial coverage: avg (LB) averages only languages with data; record how many.
    ws.cell(OPENML_LB_COVERAGE, 1, "languages (LB)")
    for i, (_, metrics) in enumerate(columns):
        ws.cell(OPENML_LB_COVERAGE, model_cols[i], _lb_coverage(metrics))

    # Cell formatting: percentages for numeric data, column widths.
    pct_fmt = "0.00%"
    for r in (
        list(range(ML_START, ml_avg_row + 1))
        + list(range(OPENLONG_START, OPENLONG_AVG + 1))
        + list(range(OPENEXT_START, OPENEXT_AVG + 1))
        + list(range(OPENML_LB_START, OPENML_LB_AVG + 1))
    ):
        for mc in model_cols + werr_cols:
            ws.cell(row=r, column=mc).number_format = pct_fmt

    # Row highlights.
    all_cols = [1] + model_cols + werr_cols
    header_rows = [2, ML_HEADER, OPENLONG_HEADER, OPENEXT_HEADER, OPENML_LB_HEADER]
    lang_avg_rows = [
        ML_START + offset for offset, (kind, _) in enumerate(layout) if kind == "lang_avg"
    ]
    lang_avg_rows += ext_lang_avg_rows + lb_lang_avg_rows
    overall_avg_rows = [ml_avg_row, OPENLONG_AVG, OPENEXT_AVG, OPENML_LB_AVG]
    for r in header_rows:
        for c in all_cols:
            ws.cell(row=r, column=c).fill = HEADER_FILL
    for r in lang_avg_rows:
        for c in all_cols:
            ws.cell(row=r, column=c).fill = LANG_AVG_FILL
    for r in overall_avg_rows:
        for c in all_cols:
            ws.cell(row=r, column=c).fill = OVERALL_AVG_FILL

    ws.column_dimensions["A"].width = 18
    for mc in model_cols + werr_cols:
        ws.column_dimensions[get_column_letter(mc)].width = 18

    # Center-align every cell except column A across the whole used range.
    center = Alignment(horizontal="center", vertical="center")
    for r in range(2, LAST_ROW + 1):
        for c in model_cols + werr_cols:
            ws.cell(row=r, column=c).alignment = center

    # Conditional 3-color scale on WERR columns: red for negative (regression),
    # white at 0, green for positive (WER reduction). Midpoint fixed at 0.
    for wc in werr_cols:
        col_letter = get_column_letter(wc)
        rng = f"{col_letter}{ML_START}:{col_letter}{LAST_ROW}"
        rule = ColorScaleRule(
            start_type="num", start_value=-1, start_color="FFF8696B",  # red
            mid_type="num", mid_value=0, mid_color="FFFFFFFF",          # white
            end_type="num", end_value=1, end_color="FF63BE7B",          # green
        )
        ws.conditional_formatting.add(rng, rule)

    _write_metadata_sheets(wb, columns, model_info or {}, dataset_results or {})
    for index, (title, section, specs) in enumerate(main_table_specs()):
        _write_main_table(wb, title, section, specs, columns, index)
    _write_headline_sheet(wb, columns)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("label", help="New model label (column header).")
    p.add_argument("--from-ray", nargs=2, metavar=("NODE", "JOB_ID"), action="append", default=[])
    p.add_argument("--from-text", action="append", default=[])
    p.add_argument("--metrics", help="JSON file: {dataset: wer_fraction}.")
    p.add_argument("--model-info", help="Candidate model information JSON with string-valued fields.")
    p.add_argument("--dataset-results", help="Candidate result paths JSON: {dataset: result_filepath}.")
    p.add_argument("--baseline", help="Override baseline metrics JSON.")
    p.add_argument("--baseline-label", default=BASELINE_LABEL)
    p.add_argument(
        "--extend-xlsx",
        help=(
            "Existing xlsx to extend by appending the new model as the next column. "
            "The sheet layout must match the template."
        ),
    )
    p.add_argument("--out", help="Output xlsx path (default: tmp/openasr_report/<label>.xlsx).")
    return p.parse_args()


def read_existing_xlsx(path: Path) -> List[Tuple[str, Dict[str, float]]]:
    wb = load_workbook(path, data_only=True)
    ws = next((wb[name] for name in ("appendix", "openasr") if name in wb.sheetnames), wb.active)
    # Workbooks before 2026-12-17 (sheet "openasr") start with the English block in rows 3-13.
    shift = 0 if ws.title == "appendix" else LEGACY_EN_ROWS
    if ws.title == "appendix" and ws.cell(3, 1).value == "OpenEN":
        wb.close()
        raise ValueError(
            f"{path}: unsupported intermediate layout (an 'appendix' sheet that still has the OpenEN block in "
            "rows 3-13, written only by unmerged PR #22 revisions such as 93a68e5); rebuild the report from its "
            "original metrics with the current builder."
        )

    # Discover model columns: row 3 cells with single letter values starting at B.
    model_cols: List[int] = []
    for c in range(2, ws.max_column + 1):
        v = ws.cell(row=3, column=c).value
        if isinstance(v, str) and len(v) == 1 and v.isalpha():
            model_cols.append(c)
        else:
            break

    labels: List[str] = []
    for mc in model_cols:
        v = ws.cell(row=2, column=mc).value
        labels.append(str(v) if v is not None else f"col{mc}")
    metrics_per_col: List[Dict[str, float]] = [dict() for _ in model_cols]
    layout, ml_avg_row = _ml_layout()
    # The former ten-dataset English layout has one extra row before its avg.
    # Read its remaining rows with an offset, then rebuild using the current layout.
    legacy_offset = shift + int(bool(shift) and ws.cell(OPENASR_AVG, 1).value == "urgent2024_clean")
    rows: List[Tuple[int, str]] = []
    if shift:
        rows.extend(enumerate(OPENASR_DATASETS, start=OPENASR_START))
    for offset, (kind, label) in enumerate(layout):
        if kind == "data":
            rows.append((ML_START + legacy_offset + offset, label))
    # Reports created before OpenLong support end at the ML average.
    if ws.max_row > ml_avg_row + legacy_offset:
        if ws.cell(OPENLONG_HEADER + legacy_offset, 1).value != "OpenLong":
            raise ValueError(f"{path}: incompatible OpenLong section header; rebuild with the current schema.")
        # The pooled CORAAL row was labelled "coraal" before the LF/macro split.
        r = OPENLONG_START + legacy_offset + OPENLONG_DATASETS.index(CORAAL_POOLED)
        if ws.cell(r, 1).value == "coraal":
            ws.cell(r, 1).value = OPENLONG_LABELS[CORAAL_POOLED]
        rows.extend(
            (r, OPENLONG_LABELS[ds]) for r, ds in enumerate(OPENLONG_DATASETS, start=OPENLONG_START + legacy_offset)
        )
    # Older reports lack OpenExt. Locate it by header to also accept retired
    # English/OpenLong rows and redundant avg0 rows before the new section.
    ext_headers = [
        r for r in range(OPENLONG_AVG + legacy_offset + 1, ws.max_row + 1) if ws.cell(r, 1).value == "OpenExt"
    ]
    if len(ext_headers) > 1:
        raise ValueError(f"{path}: duplicate OpenExt section headers")
    if ext_headers:
        r = ext_headers[0] + 1
        for _, datasets in OPENEXT_GROUPS:
            rows.extend(enumerate(datasets, start=r))
            r += len(datasets) + 1
    lb_headers = [r for r in range(1, ws.max_row + 1) if ws.cell(r, 1).value == "OpenML-LB"]
    if len(lb_headers) > 1:
        raise ValueError(f"{path}: duplicate OpenML-LB section headers")
    lb_rows: List[Tuple[int, str]] = []
    if lb_headers:
        # Current 11-language layout first, then the former 8-language + separate zh/hi/ur layout.
        for layout_rows in (
            _lb_layout_rows(lb_headers[0] + 1, OPENML_LB_GROUPS, []),
            _lb_layout_rows(lb_headers[0] + 1, OPENML_LB_V1_GROUPS, OPENML_LB_V1_SEPARATE),
        ):
            if all(ws.cell(r, 1).value == f"{ds} (LB)" for r, ds in layout_rows):
                lb_rows = layout_rows
                break
        else:
            raise ValueError(f"{path}: incompatible OpenML-LB layout; rebuild with the current schema.")
    for r, ds in lb_rows:
        for i, mc in enumerate(model_cols):
            v = ws.cell(r, mc).value
            if isinstance(v, (int, float)):
                metrics_per_col[i][LB_PREFIX + ds] = float(v)
    for r, ds in rows:
        if ws.cell(row=r, column=1).value != ds:
            raise ValueError(
                f"{path}: incompatible dataset layout at row {r}: expected {ds!r}, "
                f"found {ws.cell(row=r, column=1).value!r}; rebuild with the current schema."
            )
        for i, mc in enumerate(model_cols):
            v = ws.cell(row=r, column=mc).value
            if isinstance(v, (int, float)):
                metrics_per_col[i][ROW_LABEL_KEYS.get(ds, ds)] = float(v)

    wb.close()
    # English datasets, CORAAL subsets and the CORAAL macro live only in the main tables.
    main = dict(read_main_tables(path))
    from_main = {*OPENASR_AVG_DATASETS, CORAAL_MACRO, *CORAAL_SUBSET_KEYS}
    for label, metrics in zip(labels, metrics_per_col, strict=True):
        metrics.update({key: value for key, value in main.get(label, {}).items() if key in from_main})
        for key in RETIRED_DATASETS & set(metrics):
            del metrics[key]
    return list(zip(labels, metrics_per_col, strict=True))


def main() -> int:
    args = parse_args()

    new_metrics = load_metrics(args)
    if not new_metrics:
        print("[error] no metrics collected; pass --from-ray/--from-text/--metrics.", file=sys.stderr)
        return 2

    if args.extend_xlsx:
        columns = read_existing_xlsx(Path(args.extend_xlsx))
        model_info, dataset_results = read_existing_metadata(Path(args.extend_xlsx))
        if not columns:
            print(f"[warn] could not parse {args.extend_xlsx}; using baseline only.", file=sys.stderr)
    else:
        columns = []
        model_info, dataset_results = {}, {}

    if not columns:
        baseline_metrics = BASELINE_METRICS
        if args.baseline:
            baseline_metrics = load_metrics_json(Path(args.baseline))
        columns = [(args.baseline_label, baseline_metrics)]

    columns.append((args.label, new_metrics))
    if args.model_info:
        model_info[args.label] = _load_string_mapping(Path(args.model_info))
    if args.dataset_results:
        dataset_results[args.label] = canonical_mapping(
            _load_string_mapping(Path(args.dataset_results))
        )

    out_path = Path(
        args.out
        or f"tmp/openasr_report/{args.label.replace('/', '_').replace('@', '_')}.xlsx"
    )
    build_workbook(columns, out_path, model_info=model_info, dataset_results=dataset_results)
    print(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
