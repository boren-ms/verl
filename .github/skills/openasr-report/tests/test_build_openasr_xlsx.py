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
import importlib.util
import json
import sys
from pathlib import Path

import pytest
from openpyxl import load_workbook

SCRIPT = Path(__file__).parents[1] / "scripts/build_openasr_xlsx.py"
SUPPLIED = {
    "ami_clean": (6.72, 6.78),
    "earnings22-cleaned-aa-chunked": (5.02, 5.37),
    "gigaspeech_clean": (7.58, 7.52),
    "librispeech-clean": (1.26, 1.27),
    "librispeech-other": (2.74, 2.88),
    "monsoon_en_in": (3.39, 3.41),
    "spgispeech_clean": (2.15, 2.13),
    "voxpopuli-cleaned-aa": (1.63, 1.69),
    "urgent2024": (9.57, 9.00),
    "de_fleurs": (2.32, 2.24), "de_mcv": (1.90, 1.90),
    "es_fleurs": (2.71, 2.81), "es_mcv": (2.20, 2.16), "es_mls": (2.58, 2.67),
    "fr_fleurs": (2.86, 2.65), "fr_mcv": (4.17, 4.18), "fr_mls": (2.37, 2.43),
    "monsoon_hi_in": (8.78, 9.63),
    "it_fleurs": (1.30, 1.27), "it_mcv": (1.78, 1.85), "it_mls": (3.99, 4.10),
    "nl_fleurs": (3.88, 3.65), "nl_mcv": (1.64, 1.81), "nl_mls": (4.53, 3.99),
    "pt_fleurs": (3.10, 3.41), "pt_mls": (3.36, 3.27),
    "earnings21": (9.0999, 7.0),
    "earnings22": (9.8599, 11.0),
    "coraal": (14.7193, 14.0),
}


def row_of(sheet, label):
    rows = [r for r in range(1, sheet.max_row + 1) if sheet.cell(r, 1).value == label]
    assert len(rows) == 1, (label, rows)
    return rows[0]


LIBRISPEECH = {"librispeech-clean", "librispeech-other"}


def without_librispeech(metrics):
    return {key: value for key, value in metrics.items() if key not in LIBRISPEECH}


def to_former_layout(report, path, columns):
    """Rewrite a current workbook as one written before 2026-12-17: sheet "openasr" whose rows 3-13
    hold the nine English datasets (LibriSpeech included) and their mean, with no main tables."""
    workbook = load_workbook(path)
    for title in ("headline", "EN-LB7", "ML-LB", "LF"):
        del workbook[title]
    sheet = workbook["appendix"]
    sheet.title = "openasr"
    sheet.insert_rows(3, report.LEGACY_EN_ROWS)
    sheet.cell(3, 1, "OpenEN")
    for i in range(len(columns)):
        sheet.cell(3, 2 + i, chr(ord("A") + i))
    for r, ds in enumerate(report.OPENASR_DATASETS, start=report.OPENASR_START):
        sheet.cell(r, 1, ds)
        for i, (_, metrics) in enumerate(columns):
            sheet.cell(r, 2 + i, metrics.get(ds))
    sheet.cell(report.OPENASR_AVG, 1, "avg")
    return workbook


@pytest.fixture
def report():
    spec = importlib.util.spec_from_file_location("build_openasr_xlsx", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("source", ["json", "core_text", "aux_text", "ray"])
def test_canonical_english_names_populate_rows(report, tmp_path, monkeypatch, source):
    values = {"ami_clean": 0.06745362563237774, "gigaspeech_clean": 0.07368434305282773,
              "spgispeech_clean": 0.021066400716908046}
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps(values))
    namespace = "aux" if source == "aux_text" else "core"
    text = "\n".join(f"val-{namespace}/{name}/p_err/mean@1:{value}" for name, value in values.items())
    logs = tmp_path / "driver.log"
    logs.write_text(text)
    paths = {name: f"az://account/container/results/{name}/0.jsonl" for name in values}
    result_file = tmp_path / "results.json"
    result_file.write_text(json.dumps(paths))
    output = tmp_path / "report.xlsx"
    if source == "json":
        inputs = ["--metrics", str(metrics)]
    elif source == "ray":
        monkeypatch.setattr(report, "fetch_ray_logs", lambda node, sid: text)
        inputs = ["--from-ray", "scoped-node", "exact-submission"]
    else:
        inputs = ["--from-text", str(logs)]
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "candidate", *inputs,
                        "--baseline", str(metrics),
                        "--dataset-results", str(result_file), "--out", str(output)])
    assert report.main() == 0
    workbook = load_workbook(output)
    sheet = workbook["EN-LB7"]
    for name in ("ami_clean", "gigaspeech_clean", "spgispeech_clean"):
        row = row_of(sheet, name)
        assert sheet.cell(row, 3).value == pytest.approx(values[name])
        assert sheet.cell(row, 4).value == f"=1-C{row}/B{row}"
    assert sheet.cell(row_of(sheet, "avg (EN-LB7)"), 3).value == pytest.approx(sum(values.values()) / len(values))
    _, results = report.read_existing_metadata(output)
    assert results["candidate"] == paths
    workbook.close()


def test_core_p_err_wins_over_aux_regardless_of_line_order(report):
    core = "val-core/ami_clean/p_err/mean@1:0.067"
    aux = "val-aux/ami_clean/p_err/mean@1:0.08"
    for text in [core + "\n" + aux, aux + "\n" + core]:
        assert report.parse_wer_lines(text) == {"ami_clean": 0.067}


@pytest.mark.parametrize("name", ["ami", "gigaspeech", "spgispeech"])
def test_english_names_are_not_aliased(report, name):
    assert report.dataset_key(name) == name
    assert report.parse_wer_lines(f"val-core/{name}/p_err/mean@1:0.07") == {name: 0.07}


def test_baseline_and_full_report(report, tmp_path, monkeypatch):
    assert report.BASELINE_LABEL == "r2611v1"
    baseline = {key: values[0] / 100 for key, values in SUPPLIED.items()}
    candidate = {key: values[1] / 100 for key, values in SUPPLIED.items()}
    assert set(report.OPENASR_AVG_DATASETS) | {
        key for _, datasets in report.OPENASR_ML_GROUPS for key in datasets
    } | set(report.LF_DATASETS) | LIBRISPEECH == set(SUPPLIED)
    # Schema 2 JSON may name the CORAAL macro "coraal"; "coraal_macro" is always explicit.
    baseline_source = tmp_path / "historical_baseline.json"
    baseline_source.write_text(json.dumps({"schema_version": 2, **baseline}))
    source = tmp_path / "candidate.json"
    source.write_text(json.dumps({("coraal_macro" if k == "coraal" else k): v for k, v in candidate.items()}))
    output = tmp_path / "report.xlsx"
    monkeypatch.setattr(
        sys, "argv", [str(SCRIPT), "B", "--metrics", str(source), "--baseline", str(baseline_source),
         "--baseline-label", "2609r2", "--out", str(output)],
    )
    assert report.main() == 0
    workbook = load_workbook(output)
    assert workbook.sheetnames == ["headline", "EN-LB7", "ML-LB", "LF", "appendix", "model_info", "dataset_results"]
    sheet = workbook["appendix"]
    assert sheet["A3"].value == "OpenML"
    seen = set()
    for row in [*sheet.iter_rows(), *workbook["EN-LB7"].iter_rows()]:
        name = row[0].value
        if name in SUPPLIED:
            seen.add(name)
            assert row[1].value == pytest.approx(baseline[name])
            assert row[2].value == pytest.approx(candidate[name])
            assert row[3].value == f"=1-C{row[0].row}/B{row[0].row}"
            assert all(cell.number_format == "0.00%" for cell in row[1:4])
    # The CORAAL macro is only in the LF main table; LibriSpeech is not reported at all.
    assert seen == set(SUPPLIED) - {"coraal"} - LIBRISPEECH
    for ws in workbook:
        assert not LIBRISPEECH & {row[0].value for row in ws.iter_rows()}
    lf = workbook["LF"]
    r = row_of(lf, "coraal (macro)")
    assert (lf.cell(r, 2).value, lf.cell(r, 3).value) == pytest.approx((baseline["coraal"], candidate["coraal"]))
    assert lf.cell(r, 4).value == pytest.approx(1 - candidate["coraal"] / baseline["coraal"])
    # English avg: the seven leaderboard public sets, in the EN-LB7 sheet only.
    en = workbook["EN-LB7"]
    en_avg = row_of(en, "avg (EN-LB7)")
    assert en.cell(en_avg, 2).value == pytest.approx(36.06 / 700)
    assert en.cell(en_avg, 3).value == pytest.approx(35.90 / 700)
    assert sheet["B28"].value == pytest.approx(3.6366666666666667 / 100)
    assert sheet["A28"].value == "avg"
    assert f"{sheet['B28'].value:.2%}" == "3.64%"
    candidate_ml_mean = sum(
        sum(candidate[ds] for ds in datasets) / len(datasets)
        for _, datasets in report.OPENASR_ML_GROUPS
    ) / len(report.OPENASR_ML_GROUPS)
    assert sheet["C28"].value == pytest.approx(candidate_ml_mean)
    assert sheet["D28"].value == pytest.approx(1 - candidate_ml_mean / sheet["B28"].value)
    lf = workbook["LF"]
    avg = row_of(lf, "avg (LF)")
    assert lf.cell(avg, 2).value == pytest.approx(0.11226366666666667)
    assert lf.cell(avg, 3).value == pytest.approx(0.32 / 3)
    assert lf.cell(avg, 4).value == pytest.approx(1 - 0.32 / 0.336791)
    # The legacy appendix mean has no pooled CORAAL input here.
    assert sheet["A33"].value == "avg (pooled CORAAL)"
    assert sheet["B33"].value == pytest.approx((0.090999 + 0.098599) / 2)
    summaries = {
        "de avg": "2.11%",
        "es avg": "2.50%",
        "fr avg": "3.13%",
        "hi avg": "8.78%",
        "it avg": "2.36%",
        "nl avg": "3.35%",
        "pt avg": "3.23%",
    }
    for row in sheet.iter_rows(max_row=27):
        if row[0].value in summaries:
            assert f"{row[1].value:.2%}" == summaries[row[0].value]
    workbook.close()
    columns = report.read_existing_xlsx(output)
    assert columns[0][0] == "2609r2"
    assert columns[0][1] == pytest.approx(without_librispeech(baseline))
    assert columns[1][1] == pytest.approx(without_librispeech(candidate))


def test_log_names_and_latest_value(report):
    text = "\n".join([
        "val-aux/earnings22-cleaned-aa-chunked/p_err/mean@1:0.0537",
        "val-aux/fleurs_nl/p_err/mean@1:0.04",
        "val-aux/nl_fleurs/p_err/mean@1:0.0365",
        "val-aux/monsoon_hi_in/p_err/mean@1:0.0963",
        "val-aux/urgent2024/p_err/mean@1:0.09",
        "val-aux/urgent2024_clean/p_err/mean@1:0.04",
    ])
    assert report.parse_wer_lines(text) == {
        "earnings22-cleaned-aa-chunked": 0.0537,
        "nl_fleurs": 0.0365,
        "monsoon_hi_in": 0.0963,
        "urgent2024": 0.09,
        "urgent2024_clean": 0.04,
    }


def test_json_aliases_and_baseline_override(report, tmp_path, monkeypatch):
    source = tmp_path / "metrics.json"
    source.write_text(json.dumps({"fleurs_nl": 0.10, "mcv_nl": 0.20, "mls_nl": 0.30}))
    output = tmp_path / "override.xlsx"
    monkeypatch.setattr(
        sys, "argv",
        [str(SCRIPT), "B", "--metrics", str(source), "--baseline", str(source),
         "--baseline-label", "explicit", "--out", str(output)],
    )
    assert report.main() == 0
    columns = report.read_existing_xlsx(output)
    assert columns[0][0] == "explicit"
    assert columns[0][1] == columns[1][1] == {"nl_fleurs": 0.10, "nl_mcv": 0.20, "nl_mls": 0.30}


def test_rejects_old_dataset_layout(report, tmp_path):
    output = tmp_path / "old.xlsx"
    report.build_workbook([(report.BASELINE_LABEL, report.BASELINE_METRICS)], output)
    workbook = load_workbook(output)
    workbook["appendix"]["A4"] = "ami"
    workbook.save(output)
    workbook.close()
    with pytest.raises(ValueError, match="incompatible dataset layout at row 4"):
        report.read_existing_xlsx(output)


def test_partial_coverage_deltas_use_matched_datasets(report, tmp_path):
    baseline = {"ami_clean": 0.10, "spgispeech_clean": 0.40, "de_fleurs": 0.10, "de_mcv": 0.30}
    candidate = {"ami_clean": 0.05, "de_fleurs": 0.20}
    output = tmp_path / "partial.xlsx"
    report.build_workbook([("baseline", baseline), ("candidate", candidate)], output)
    workbook = load_workbook(output)
    sheet, en = workbook["appendix"], workbook["EN-LB7"]
    ami, avg = row_of(en, "ami_clean"), row_of(en, "avg (EN-LB7)")
    assert en.cell(ami, 4).value == f"=1-C{ami}/B{ami}"
    assert en.cell(avg, 4).value == pytest.approx(0.50)
    assert en.cell(avg, 2).value == pytest.approx(0.25)
    assert en.cell(avg, 3).value == pytest.approx(0.05)
    assert en.cell(avg, 4).comment is None
    assert sheet["D4"].value == "=1-C4/B4"
    assert sheet["D6"].value == pytest.approx(-1.0)
    assert sheet["D28"].value == pytest.approx(-1.0)
    assert sheet["D28"].comment is None
    for ds in ("earnings22-cleaned-aa-chunked", "spgispeech_clean", "urgent2024"):
        assert en.cell(row_of(en, ds), 4).value is None
        assert en.cell(row_of(en, ds), 4).comment is None
    assert sheet["D5"].value is None and sheet["D5"].comment is None
    assert sheet.max_row == report.LAST_ROW
    assert all(cell.comment is None for row in sheet for cell in row)
    assert all(cell.value is None for cell in sheet[1])
    workbook.close()


def test_zero_baseline_and_zero_candidate(report, tmp_path):
    output = tmp_path / "zeros.xlsx"
    report.build_workbook([
        ("baseline", {"ami_clean": 0.0, "spgispeech_clean": 0.10, "de_fleurs": 0.0}),
        ("candidate", {"ami_clean": 0.05, "spgispeech_clean": 0.0, "de_fleurs": 0.0}),
    ], output)
    workbook = load_workbook(output)
    sheet, en = workbook["appendix"], workbook["EN-LB7"]
    ami, spgi, avg = (row_of(en, label) for label in ("ami_clean", "spgispeech_clean", "avg (EN-LB7)"))
    assert en.cell(ami, 4).value is None
    assert en.cell(ami, 4).comment is None
    assert en.cell(spgi, 4).value == f"=1-C{spgi}/B{spgi}"
    assert en.cell(spgi, 3).value == 0
    assert en.cell(avg, 4).value == pytest.approx(0.5)
    assert sheet["D28"].value is None
    assert sheet["D28"].comment is None
    workbook.close()


def test_ml_macro_mean_and_werr_use_matched_language_coverage(report, tmp_path):
    baseline = {
        "de_fleurs": 0.10, "de_mcv": 0.30,
        "fr_fleurs": 0.60, "fr_mcv": 0.80, "fr_mls": 0.90,
        "monsoon_hi_in": 0.90,
    }
    candidate = {"de_fleurs": 0.05, "fr_fleurs": 0.15, "fr_mcv": 0.20}
    output = tmp_path / "macro.xlsx"
    report.build_workbook([("baseline", baseline), ("candidate", candidate)], output)
    workbook = load_workbook(output)
    sheet = workbook["appendix"]
    assert sheet["B28"].value == pytest.approx((0.20 + 2.30 / 3 + 0.90) / 3)
    assert sheet["C28"].value == pytest.approx((0.05 + 0.175) / 2)
    assert sheet["D28"].value == pytest.approx(1 - 0.1125 / 0.40)
    assert sheet["D28"].value != pytest.approx(1 - 0.40 / 1.50)
    workbook.close()


def test_no_common_ml_language_leaves_werr_blank(report, tmp_path):
    output = tmp_path / "unmatched.xlsx"
    report.build_workbook([
        ("baseline", {"de_fleurs": 0.10}),
        ("candidate", {"fr_fleurs": 0.20}),
    ], output)
    workbook = load_workbook(output)
    sheet = workbook["appendix"]
    assert sheet["B28"].value == pytest.approx(0.10)
    assert sheet["C28"].value == pytest.approx(0.20)
    assert sheet["D28"].value is None
    workbook.close()


def test_every_model_gets_its_own_delta(report, tmp_path, monkeypatch):
    prior = tmp_path / "prior.xlsx"
    baseline = {"ami_clean": 0.10}
    report.build_workbook([("baseline", baseline), ("better", {"ami_clean": 0.05})], prior)
    candidate = tmp_path / "candidate.json"
    candidate.write_text(json.dumps({"ami_clean": 0.20}))
    output = tmp_path / "extended.xlsx"
    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT), "worse", "--metrics", str(candidate),
        "--extend-xlsx", str(prior), "--out", str(output),
    ])
    assert report.main() == 0
    workbook = load_workbook(output)
    sheet, en = workbook["appendix"], workbook["EN-LB7"]
    ami, avg = row_of(en, "ami_clean"), row_of(en, "avg (EN-LB7)")
    assert en.cell(ami, 5).value == f"=1-C{ami}/B{ami}"
    assert en.cell(ami, 6).value == f"=1-D{ami}/B{ami}"
    assert en.cell(avg, 5).value == pytest.approx(0.5)
    assert en.cell(avg, 6).value == pytest.approx(-1.0)
    assert len(sheet.conditional_formatting) == 2
    for key in sheet.conditional_formatting:
        rules = sheet.conditional_formatting[key]
        assert rules[0].colorScale.cfvo[1].val == 0
    workbook.close()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1])
def test_invalid_error_rate_is_rejected(report, tmp_path, value):
    with pytest.raises(ValueError, match="finite, nonnegative"):
        report.build_workbook([("baseline", {"ami_clean": value})], tmp_path / "invalid.xlsx")


def test_metadata_round_trip_and_extension(report, tmp_path, monkeypatch):
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({
        "ami_clean": 0.05, "de_fleurs": 0.02,
        "urgent2024": 0.09,
    }))
    model_path = tmp_path / "model.json"
    result_path = tmp_path / "results.json"
    prior = tmp_path / "prior.xlsx"
    first = {
        "model_path": "az://account/container/model1/qwen_hf",
        "config": "recipe/phimm/config/eval/example.yaml",
        "node": "verl-n4-i4",
        "ray_job_id": "raysubmit_first",
        "wandb_url": "https://wandb.example/project/runs/first",
        "code_snapshot": "abc123",
    }
    first_results = {
        "ami_clean": "az://account/container/model1/ami/0.jsonl",
        "de_fleurs": "/results/model1/de_fleurs/result_details.jsonl",
        "urgent2024": "/results/model1/urgent2024/0.jsonl",
    }
    model_path.write_text(json.dumps(first))
    result_path.write_text(json.dumps({**first_results, "fleurs_de": first_results["de_fleurs"]}))
    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT), "first", "--metrics", str(metrics),
        "--model-info", str(model_path), "--dataset-results", str(result_path), "--out", str(prior),
    ])
    assert report.main() == 0
    info, results = report.read_existing_metadata(prior)
    assert info["first"] == first
    assert info["r2611v1"] == {}
    assert results == {"first": first_results}
    second = {"model_path": "/models/second", "ray_job_id": "raysubmit_second"}
    second_results = {"ami_clean": "/results/second/ami/0.jsonl"}
    model_path.write_text(json.dumps(second))
    result_path.write_text(json.dumps(second_results))
    output = tmp_path / "extended.xlsx"
    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT), "second", "--metrics", str(metrics), "--extend-xlsx", str(prior),
        "--model-info", str(model_path), "--dataset-results", str(result_path), "--out", str(output),
    ])
    assert report.main() == 0
    info, results = report.read_existing_metadata(output)
    assert info == {"r2611v1": {}, "first": first, "second": second}
    assert results == {"first": first_results, "second": second_results}
    workbook = load_workbook(output)
    assert workbook.sheetnames == ["headline", "EN-LB7", "ML-LB", "LF", "appendix", "model_info", "dataset_results"]
    assert workbook["appendix"].max_row == report.LAST_ROW
    assert workbook["model_info"].max_row == 4
    assert workbook["dataset_results"].max_row == 1 + 3 * 34  # LibriSpeech is not reported
    assert all(cell.comment is None for sheet in workbook for row in sheet for cell in row)
    workbook.close()


def test_metric_only_workbook_metadata_is_optional(report, tmp_path):
    path = tmp_path / "legacy.xlsx"
    report.build_workbook([("baseline", {"ami_clean": 0.1})], path)
    workbook = load_workbook(path)
    del workbook["model_info"]
    del workbook["dataset_results"]
    workbook.save(path)
    workbook.close()
    assert report.read_existing_metadata(path) == ({}, {})
    assert report.read_existing_xlsx(path) == [("baseline", {"ami_clean": 0.1})]


def test_unknown_metadata_is_rejected(report, tmp_path):
    with pytest.raises(ValueError, match="unknown model information fields"):
        report.build_workbook([("candidate", {})], tmp_path / "bad.xlsx",
                              model_info={"candidate": {"model_paht": "wrong key"}})
    with pytest.raises(ValueError, match="unknown dataset result names"):
        report.build_workbook([("candidate", {})], tmp_path / "bad.xlsx",
                              dataset_results={"candidate": {"wrong_dataset": "/some/result.jsonl"}})


def test_lf_logs_metadata_and_extension(report, tmp_path, monkeypatch):
    baseline = {ds: round(SUPPLIED[ds][0] / 100, 8) for ds in report.LF_DATASETS}
    candidate = {ds: value / 2 for ds, value in baseline.items()}
    baseline_source = tmp_path / "baseline.json"
    baseline_source.write_text(json.dumps({"coraal_macro" if k == "coraal" else k: v for k, v in baseline.items()}))
    logs = tmp_path / "eval.log"
    # coraal/p_err is the pooled WER and coraal/macro_p_err the macro; openlong/macro_p_err is only checked.
    logs.write_text(
        "\n".join(
            [f"val-aux/{ds}/p_err/mean@1:{candidate[ds]}" for ds in ("earnings21", "earnings22")]
            + [
                f"val-core/coraal/macro_p_err/mean@1:{candidate['coraal']}",
                "val-core/coraal/p_err/mean@1:0.07",
                f"val-core/openlong/macro_p_err/mean@1:{sum(candidate.values()) / 3}",
            ]
        )
    )
    results = {ds: f"az://account/container/candidate/val_data_gen/{ds}/0.jsonl" for ds in candidate}
    result_file = tmp_path / "results.json"
    result_file.write_text(json.dumps(results))
    prior = tmp_path / "openlong.xlsx"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "candidate",
            "--from-text",
            str(logs),
            "--baseline",
            str(baseline_source),
            "--dataset-results",
            str(result_file),
            "--out",
            str(prior),
        ],
    )
    assert report.main() == 0
    assert report.read_existing_metadata(prior)[1] == {"candidate": results}
    assert report.read_existing_xlsx(prior)[1] == ("candidate", {**candidate, "coraal_pooled": 0.07})
    output = tmp_path / "extended.xlsx"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "next",
            "--from-text",
            str(logs),
            "--extend-xlsx",
            str(prior),
            "--out",
            str(output),
        ],
    )
    assert report.main() == 0
    assert report.read_existing_metadata(output)[1] == {"candidate": results}
    workbook = load_workbook(output)
    sheet = workbook["LF"]
    rows = [row_of(sheet, label) for label in ("earnings21", "earnings22", "coraal (macro)", "avg (LF)")]
    for row in rows[:2]:
        assert sheet.cell(row, 5).value == f"=1-C{row}/B{row}"
        assert sheet.cell(row, 6).value == f"=1-D{row}/B{row}"
    avg = rows[-1]
    assert sheet.cell(avg, 2).value == pytest.approx(sum(baseline.values()) / 3)
    for row in rows[2:]:
        assert sheet.cell(row, 5).value == pytest.approx(0.5)
        assert sheet.cell(row, 6).value == pytest.approx(0.5)
    for column in range(2, 7):
        cell = sheet.cell(avg, column)
        assert cell.number_format == "0.00%"
        assert cell.alignment.horizontal == "center"
        assert cell.fill == report.OVERALL_AVG_FILL
    assert sheet.cell(row_of(sheet, "datasets"), 3).value == "3/3"
    appendix = workbook["appendix"]
    assert appendix["A29"].value == "OpenLong"
    assert appendix["A32"].value == "coraal (pooled)"
    assert appendix["C32"].value == pytest.approx(0.07)
    assert appendix["B32"].value is None
    assert appendix["C28"].value is None
    for key in appendix.conditional_formatting:
        assert str(key.sqref).endswith(str(report.LAST_ROW))
        assert appendix.conditional_formatting[key][0].colorScale.cfvo[1].val == 0
    workbook.close()


@pytest.mark.parametrize(
    "candidate, expected_werr",
    [
        ({"earnings21": 0.05}, 0.5),
        ({"earnings21": 0.20}, -1.0),
        ({"earnings21": 0.0}, 1.0),
        ({"coraal": 0.05}, None),
    ],
)
def test_lf_partial_coverage_and_zero_baseline(report, tmp_path, candidate, expected_werr):
    output = tmp_path / "partial.xlsx"
    report.build_workbook(
        [
            ("baseline", {"earnings21": 0.10, "earnings22": 0.30, "coraal": 0.0}),
            ("candidate", candidate),
        ],
        output,
    )
    workbook = load_workbook(output)
    sheet = workbook["LF"]
    e21, e22, coraal, avg = (
        row_of(sheet, label) for label in ("earnings21", "earnings22", "coraal (macro)", "avg (LF)")
    )
    assert sheet.cell(avg, 2).value == pytest.approx(0.40 / 3)
    assert sheet.cell(avg, 3).value == pytest.approx(next(iter(candidate.values())))
    if expected_werr is None:
        assert sheet.cell(avg, 4).value is None
    else:
        assert sheet.cell(avg, 4).value == pytest.approx(expected_werr)
        assert sheet.cell(e21, 4).value == f"=1-C{e21}/B{e21}"
    assert sheet.cell(e22, 4).value is None
    assert sheet.cell(coraal, 4).value is None
    workbook.close()


def test_extend_pre_openlong_report_preserves_existing_values(report, tmp_path, monkeypatch):
    prior = tmp_path / "legacy.xlsx"
    columns = [("baseline", {"ami_clean": 0.1}), ("first", {"ami_clean": 0.05})]
    report.build_workbook(columns, prior)
    workbook = load_workbook(prior)
    workbook["appendix"].delete_rows(29, report.LAST_ROW - 28)
    workbook.save(prior)
    workbook.close()
    assert report.read_existing_xlsx(prior) == columns
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"earnings21": 0.05}))
    output = tmp_path / "extended.xlsx"
    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT), "long", "--metrics", str(metrics),
        "--extend-xlsx", str(prior), "--out", str(output),
    ])
    assert report.main() == 0
    assert report.read_existing_xlsx(output) == columns + [("long", {"earnings21": 0.05})]
    workbook = load_workbook(output)
    assert workbook["appendix"]["B30"].value is None
    assert workbook["appendix"]["F30"].value is None
    workbook.close()


def test_rejects_mismatched_openlong_layout(report, tmp_path):
    output = tmp_path / "bad.xlsx"
    report.build_workbook([("baseline", report.BASELINE_METRICS)], output)
    workbook = load_workbook(output)
    workbook["appendix"]["A32"] = "earnings22-cleaned-aa-chunked"
    workbook.save(output)
    workbook.close()
    with pytest.raises(ValueError, match="incompatible dataset layout at row 32"):
        report.read_existing_xlsx(output)


@pytest.mark.parametrize(
    "candidate, expected_mean, expected_werr",
    [
        ({"earnings22_cleaned_aa": 0.99}, None, None),
        ({"earnings21": 0.05, "earnings22_cleaned_aa": 0.99}, 0.05, 0.5),
        ({"earnings21": 0.20, "earnings22": 0.0, "earnings22_cleaned_aa": 0.99}, 0.10, 0.5),
    ],
)
def test_lf_avg_excludes_cleaned_and_matches_coverage(report, tmp_path, candidate, expected_mean, expected_werr):
    output = tmp_path / "avg.xlsx"
    baseline = {"earnings21": 0.10, "earnings22": 0.30, "coraal": 0.20, "earnings22_cleaned_aa": 0.01}
    report.build_workbook([("baseline", baseline), ("candidate", candidate)], output)
    workbook = load_workbook(output)
    sheet = workbook["LF"]
    avg = row_of(sheet, "avg (LF)")
    assert "earnings22_cleaned_aa" not in [row[0].value for row in sheet]
    assert sheet.cell(avg, 2).value == pytest.approx(0.20)
    if expected_mean is None:
        assert sheet.cell(avg, 3).value is None
        assert sheet.cell(avg, 4).value is None
    else:
        assert sheet.cell(avg, 3).value == pytest.approx(expected_mean)
        assert sheet.cell(avg, 4).value == pytest.approx(expected_werr)
    workbook.close()


def test_extend_drops_redundant_avg0_and_preserves_metrics_and_metadata(report, tmp_path):
    prior = tmp_path / "prior.xlsx"
    columns = [("baseline", report.BASELINE_METRICS), ("candidate", {"earnings21": 0.05})]
    info = {"baseline": {}, "candidate": {"model_path": "az://account/container/candidate"}}
    results = {"candidate": {"earnings21": "az://account/container/results/earnings21/0.jsonl"}}
    report.build_workbook(columns, prior, model_info=info, dataset_results=results)
    workbook = load_workbook(prior)
    workbook["appendix"].append(["avg0", 0.1076, 0.05])
    workbook.save(prior)
    workbook.close()
    loaded = report.read_existing_xlsx(prior)
    loaded_info, loaded_results = report.read_existing_metadata(prior)
    assert loaded == columns
    assert (loaded_info, loaded_results) == (info, results)
    output = tmp_path / "updated.xlsx"
    report.build_workbook(loaded, output, model_info=loaded_info, dataset_results=loaded_results)
    assert report.read_existing_xlsx(output) == columns
    assert report.read_existing_metadata(output) == (info, results)
    workbook = load_workbook(output)
    assert workbook["appendix"].max_row == report.LAST_ROW
    assert "avg0" not in [row[0].value for row in workbook["appendix"]]
    assert workbook["appendix"]["C33"].value == pytest.approx(0.05)
    workbook.close()


def test_r2611v1_default_scores_and_historical_extension(report, tmp_path, monkeypatch):
    candidate = {
        "ami_clean": 0.06,
        "spgispeech_clean": 0.02,
        "urgent2024_clean": 0.04,
        "earnings22_cleaned_aa": 0.05,
        "earnings21": 0.09,
    }
    metrics = tmp_path / "candidate.json"
    metrics.write_text(json.dumps(candidate))
    output = tmp_path / "current.xlsx"
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "candidate", "--metrics", str(metrics), "--out", str(output)])
    assert report.main() == 0
    workbook = load_workbook(output)
    sheet, en = workbook["appendix"], workbook["EN-LB7"]
    assert sheet["B2"].value == "r2611v1"
    ami, e22, spgi, avg = (
        row_of(en, label)
        for label in ("ami_clean", "earnings22-cleaned-aa-chunked", "spgispeech_clean", "avg (EN-LB7)")
    )
    assert en.cell(ami, 2).value == pytest.approx(0.0668)
    assert en.cell(spgi, 2).value == pytest.approx(0.0210)
    assert en.cell(spgi, 4).value == f"=1-C{spgi}/B{spgi}"
    assert en.cell(e22, 2).value == pytest.approx(0.0526)
    assert "earnings22_cleaned_aa" not in [row[0].value for row in sheet]
    assert en.cell(avg, 2).value == pytest.approx(0.3577 / 7)
    assert en.cell(avg, 4).value == pytest.approx(1 - 0.08 / 0.0878)
    assert sheet["B28"].value == pytest.approx(3.8195238095238095 / 100)
    # r2611v1 has no pooled CORAAL: the legacy appendix mean covers only Earnings21/22.
    assert sheet["B32"].value is None
    assert sheet["B33"].value == pytest.approx((0.0921 + 0.1005) / 2)
    assert sheet["D33"].value == pytest.approx(1 - 0.09 / 0.0921)
    lf = workbook["LF"]
    assert lf.cell(row_of(lf, "coraal (macro)"), 2).value == pytest.approx(0.1302)
    assert lf.cell(row_of(lf, "avg (LF)"), 2).value == pytest.approx(0.1076)
    assert lf.cell(row_of(lf, "avg (LF)"), 4).value == pytest.approx(1 - 0.09 / 0.0921)
    assert lf.cell(row_of(lf, "datasets"), 2).value == "3/3"
    assert report.BASELINE_SUPPLEMENTARY_METRICS == {"hy_fleurs": 0.0638, "hy_mcv": 0.119}
    workbook.close()

    historical = tmp_path / "historical.xlsx"
    old_baseline = {key: values[0] / 100 for key, values in SUPPLIED.items()}
    report.build_workbook([("2609r2", old_baseline)], historical)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "candidate", "--metrics", str(metrics),
                                    "--extend-xlsx", str(historical), "--out", str(output)])
    assert report.main() == 0
    columns = report.read_existing_xlsx(output)
    assert columns[0][0] == "2609r2"
    assert columns[0][1] == pytest.approx(without_librispeech(old_baseline))


def test_retired_urgent_clean_is_removed_from_new_and_extended_reports(report, tmp_path, monkeypatch):
    prior = tmp_path / "prior.xlsx"
    columns = [("historical", {"urgent2024": 0.10, "urgent2024_clean": 0.90,
                               "de_fleurs": 0.03, "earnings21": 0.20})]
    info = {"historical": {"model_path": "/models/historical"}}
    paths = {"historical": {"urgent2024": "/results/urgent/0.jsonl",
                             "urgent2024_clean": "/results/clean/0.jsonl"}}
    report.build_workbook(columns, prior, model_info=info, dataset_results=paths)
    workbook = load_workbook(prior)
    assert all("urgent2024_clean" not in [row[0].value for row in ws] for ws in workbook)
    en = workbook["EN-LB7"]
    assert en.cell(row_of(en, "avg (EN-LB7)"), 2).value == pytest.approx(0.10)
    assert "urgent2024_clean" not in [row[1].value for row in workbook["dataset_results"]]
    workbook.close()

    # Simulate the former layout, including retired metrics and result metadata.
    workbook = to_former_layout(report, prior, columns)
    sheet = workbook["openasr"]
    sheet.insert_rows(13)
    sheet["A13"] = "urgent2024_clean"
    sheet["B13"] = 0.90
    sheet["B14"] = 0.50
    workbook["dataset_results"].append(["historical", "urgent2024_clean", "/results/clean/0.jsonl"])
    workbook.save(prior)
    workbook.close()
    expected = {key: value for key, value in columns[0][1].items() if key != "urgent2024_clean"}
    assert report.read_existing_xlsx(prior) == [("historical", expected)]

    metrics = tmp_path / "candidate.json"
    metrics.write_text(json.dumps({"urgent2024": 0.05, "urgent2024_clean": 0.99}))
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"urgent2024": "/candidate/urgent/0.jsonl",
                                   "urgent2024_clean": "/candidate/clean/0.jsonl"}))
    output = tmp_path / "extended.xlsx"
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "candidate", "--metrics", str(metrics),
                                    "--dataset-results", str(results),
                                    "--extend-xlsx", str(prior), "--out", str(output)])
    assert report.main() == 0
    assert report.read_existing_xlsx(output) == [("historical", expected), ("candidate", {"urgent2024": 0.05})]
    final_info, final_results = report.read_existing_metadata(output)
    assert final_info["historical"] == info["historical"]
    assert final_results == {"historical": {"urgent2024": "/results/urgent/0.jsonl"},
                             "candidate": {"urgent2024": "/candidate/urgent/0.jsonl"}}
    workbook = load_workbook(output)
    sheet, en = workbook["appendix"], workbook["EN-LB7"]
    assert sheet.max_row == report.LAST_ROW
    avg = row_of(en, "avg (EN-LB7)")
    assert en.cell(avg, 2).value == pytest.approx(0.10)
    assert en.cell(avg, 3).value == pytest.approx(0.05)
    assert en.cell(avg, 4).value == pytest.approx(0.50)
    assert sheet["B4"].value == pytest.approx(0.03)
    assert sheet["B30"].value == pytest.approx(0.20)
    workbook.close()


def test_confirmed_earnings22_cleaned_alias(report):
    assert report.dataset_key("earnings22-cleaned-aa") == "earnings22-cleaned-aa-chunked"
    assert report.canonical_mapping({"earnings22-cleaned-aa": 0.0526}) == {
        "earnings22-cleaned-aa-chunked": 0.0526}
    assert report.parse_wer_lines("val-core/earnings22-cleaned-aa/p_err/mean@1:0.0526") == {
        "earnings22-cleaned-aa-chunked": 0.0526}
    with pytest.raises(ValueError, match="Conflicting inputs"):
        report.canonical_mapping({"earnings22-cleaned-aa": 0.05,
                                  "earnings22-cleaned-aa-chunked": 0.06})


def test_extend_removes_cleaned_earnings22_from_openlong(report, tmp_path, monkeypatch):
    prior = tmp_path / "prior.xlsx"
    report.build_workbook([("r2611v1", report.BASELINE_METRICS)], prior)
    workbook = load_workbook(prior)
    sheet = workbook["appendix"]
    sheet.insert_rows(33)
    sheet["A33"] = "earnings22_cleaned_aa"
    sheet["B33"] = 0.0526
    workbook["dataset_results"].append(["r2611v1", "earnings22_cleaned_aa", "/old/cleaned/0.jsonl"])
    workbook.save(prior)
    workbook.close()
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"earnings21": 0.09, "earnings22_cleaned_aa": 0.99,
                                   "earnings22-cleaned-aa-chunked": 0.05}))
    paths = tmp_path / "paths.json"
    paths.write_text(json.dumps({"earnings22_cleaned_aa": "/candidate/old/0.jsonl",
                                 "earnings22-cleaned-aa-chunked": "/candidate/english/0.jsonl"}))
    output = tmp_path / "new.xlsx"
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "candidate", "--metrics", str(metrics),
                                    "--dataset-results", str(paths),
                                    "--extend-xlsx", str(prior), "--out", str(output)])
    assert report.main() == 0
    workbook = load_workbook(output)
    sheet, en = workbook["appendix"], workbook["EN-LB7"]
    assert sheet.max_row == report.LAST_ROW
    e22 = row_of(en, "earnings22-cleaned-aa-chunked")
    assert en.cell(e22, 2).value == pytest.approx(0.0526)
    assert en.cell(e22, 3).value == pytest.approx(0.05)
    assert [sheet.cell(row, 1).value for row in (30, 31, 32)] == ["earnings21", "earnings22", "coraal (pooled)"]
    assert "earnings22_cleaned_aa" not in [row[0].value for row in sheet]
    lf = workbook["LF"]
    row = row_of(lf, "avg (LF)")
    assert lf.cell(row, 2).value == pytest.approx(0.1076)
    assert lf.cell(row, 3).value == pytest.approx(0.09)
    assert lf.cell(row, 4).value == pytest.approx(1 - 0.09 / 0.0921)
    assert "earnings22_cleaned_aa" not in [row[1].value for row in workbook["dataset_results"]]
    workbook.close()
    assert report.read_existing_metadata(output)[1] == {
        "candidate": {"earnings22-cleaned-aa-chunked": "/candidate/english/0.jsonl"}}


@pytest.mark.parametrize("source", ["json", "logs"])
def test_librispeech_inputs_are_accepted_but_not_reported(report, tmp_path, monkeypatch, source):
    values = {"ls_clean": 0.01, "ls_other": 0.02, "ami_clean": 0.05}
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps(values))
    logs = tmp_path / "eval.log"
    logs.write_text("\n".join(f"val-core/{name}/p_err/mean@1:{value}" for name, value in values.items()))
    paths = {name: f"/results/{name}/0.jsonl" for name in values}
    results = tmp_path / "results.json"
    results.write_text(json.dumps(paths))
    output = tmp_path / "report.xlsx"
    inputs = ["--metrics", str(metrics)] if source == "json" else ["--from-text", str(logs)]
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "candidate", *inputs,
                                    "--dataset-results", str(results), "--out", str(output)])
    assert report.main() == 0
    workbook = load_workbook(output)
    # LibriSpeech is in no sheet (no rows, no legacy English average) and not in the result paths.
    for ws in workbook:
        labels = {row[0].value for row in ws.iter_rows()} | {row[1].value for row in ws.iter_rows()}
        assert not LIBRISPEECH & labels
        assert "EN avg (legacy, 9 sets)" not in labels
    en = workbook["EN-LB7"]
    assert en.cell(row_of(en, "avg (EN-LB7)"), 3).value == pytest.approx(0.05)
    workbook.close()
    assert report.read_existing_metadata(output)[1]["candidate"] == {"ami_clean": "/results/ami_clean/0.jsonl"}
    assert report.read_existing_xlsx(output)[1] == ("candidate", {"ami_clean": 0.05})


@pytest.mark.parametrize("source", ["json", "logs"])
def test_openext_inputs_baseline_averages_and_metadata(report, tmp_path, monkeypatch, source):
    # Unequal coverage distinguishes language-weighted from dataset-weighted means.
    values = {"fleurs_zh": 0.01, "fleurs_vi": 0.02, "mcv_vi": 0.04,
              "eslo_telephony_fr": 0.20, "accueil_ubs_fr": 0.40}
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps(values))
    logs = tmp_path / "eval.log"
    logs.write_text("\n".join(f"val-core/{ds}/p_err/mean@1:{v}" for ds, v in values.items()))
    paths = {ds: f"/results/{ds}/0.jsonl" for ds in values}
    results = tmp_path / "results.json"
    results.write_text(json.dumps(paths))
    output = tmp_path / "openext.xlsx"
    inputs = ["--metrics", str(metrics)] if source == "json" else ["--from-text", str(logs)]
    monkeypatch.setattr(
        sys, "argv", [str(SCRIPT), "candidate", *inputs, "--dataset-results", str(results), "--out", str(output)]
    )
    assert report.main() == 0
    workbook = load_workbook(output)
    sheet = workbook["appendix"]
    assert [sheet.cell(r, 1).value for r in range(34, 42)] == [
        "OpenExt",
        "zh_fleurs",
        "zh_aishell1",
        "zh avg",
        "vi_fleurs",
        "vi_mcv",
        "vi avg",
        "avg",
    ]
    for row, expected in {
        35: 0.0297,
        36: 0.0845,
        37: 0.0571,
        38: 0.0419,
        39: 0.0812,
        40: 0.06155,
        41: 0.059325,
    }.items():
        assert sheet.cell(row, 2).value == pytest.approx(expected)
    assert sheet["C41"].value == pytest.approx((0.01 + 0.03) / 2)
    assert sheet["D41"].value == pytest.approx(1 - 0.02 / ((0.0297 + 0.06155) / 2))
    assert sheet["D37"].value == pytest.approx(1 - 0.01 / 0.0297)
    for row in (35, 38, 39):
        assert sheet.cell(row, 4).value == f"=1-C{row}/B{row}"
    assert sheet["C36"].value is None
    assert sheet["D36"].value is None
    assert sheet.max_row == report.LAST_ROW
    assert "eslo_telephony_fr" not in [row[0].value for row in sheet]
    assert "accueil_ubs_fr" not in [row[0].value for row in sheet]
    for row in range(35, 42):
        for col in range(2, 5):
            cell = sheet.cell(row, col)
            assert cell.number_format == "0.00%"
            assert cell.alignment.horizontal == "center"
    assert sheet["A34"].fill == report.HEADER_FILL
    assert sheet["A37"].fill == report.LANG_AVG_FILL
    assert sheet["A41"].fill == report.OVERALL_AVG_FILL
    workbook.close()
    assert report.read_existing_metadata(output)[1] == {
        "candidate": {
            k: v for k, v in report.canonical_mapping(paths).items() if k not in {"eslo_telephony_fr", "accueil_ubs_fr"}
        }
    }
    expected = {
        k: v for k, v in report.canonical_mapping(values).items() if k not in {"eslo_telephony_fr", "accueil_ubs_fr"}
    }
    assert report.read_existing_xlsx(output)[1] == ("candidate", expected)


@pytest.mark.parametrize(
    "baseline, candidate, expected",
    [
        ({"zh_fleurs": 0.10}, {"zh_fleurs": 0.0}, 1.0),
        ({"zh_fleurs": 0.10}, {"zh_fleurs": 0.20}, -1.0),
        ({"zh_fleurs": 0.0}, {"zh_fleurs": 0.10}, None),
        ({"zh_fleurs": 0.10}, {"vi_fleurs": 0.10}, None),
    ],
)
def test_openext_missing_zero_and_negative_werr(report, tmp_path, baseline, candidate, expected):
    output = tmp_path / "edge.xlsx"
    report.build_workbook([("baseline", baseline), ("candidate", candidate)], output)
    workbook = load_workbook(output)
    value = workbook["appendix"]["D41"].value
    assert value is None if expected is None else value == pytest.approx(expected)
    workbook.close()


@pytest.mark.parametrize("legacy", [False, True])
def test_openext_extension_preserves_metrics_metadata_and_missing_baseline(report, tmp_path, monkeypatch, legacy):
    prior = tmp_path / "prior.xlsx"
    baseline = {"ami_clean": 0.1}
    first = {"ami_clean": 0.05} if legacy else {"zh_fleurs": 0.02}
    info = {"first": {"model_path": "/models/first"}}
    results = {"first": {next(iter(first)): "/results/first/0.jsonl"}}
    report.build_workbook([("historical", baseline), ("first", first)], prior,
                          model_info=info, dataset_results=results)
    if legacy:
        workbook = load_workbook(prior)
        workbook["appendix"].delete_rows(34, 11)
        workbook.save(prior)
        workbook.close()
    metrics = tmp_path / "candidate.json"
    metrics.write_text(json.dumps({"zh_fleurs": 0.01, "vi_mcv": 0.03}))
    output = tmp_path / "extended.xlsx"
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "next", "--metrics", str(metrics),
                                    "--extend-xlsx", str(prior), "--out", str(output)])
    assert report.main() == 0
    assert report.read_existing_xlsx(output) == [
        ("historical", baseline), ("first", first), ("next", {"zh_fleurs": 0.01, "vi_mcv": 0.03})]
    loaded_info, loaded_results = report.read_existing_metadata(output)
    assert loaded_info["first"] == info["first"]
    assert loaded_results == results
    workbook = load_workbook(output)
    sheet = workbook["appendix"]
    assert sheet["B35"].value is None
    assert sheet["B41"].value is None
    assert sheet["E41"].value is None
    assert sheet["F41"].value is None
    assert sheet["D41"].value == pytest.approx(0.02)
    workbook.close()


def test_openml_lb_section_layout_averages_and_extension(report, tmp_path, monkeypatch):
    lines = []
    candidate = {}
    for lang, datasets in report.OPENML_LB_GROUPS:
        for k, ds in enumerate(datasets):
            value = 0.01 * (k + 1) + (0.10 if lang == "hy" else 0.0)
            candidate[ds] = value
            # Corpus-first names are accepted for the new languages as well.
            name = f"{ds.split('_', 1)[1]}_{lang}" if ds.startswith(f"{lang}_") else ds
            lines.append(f"val-core/{name}/lb_p_err/mean@1:{value}")
    lines.append("val-core/de_fleurs/p_err/mean@1:0.5")
    log = tmp_path / "eval.log"
    log.write_text("\n".join(lines))
    parsed = report.parse_wer_lines(log.read_text())
    assert parsed["de_fleurs"] == 0.5
    assert parsed["lb:de_fleurs"] == pytest.approx(0.01)
    assert parsed["lb:hy_mcv"] == pytest.approx(0.12)
    assert parsed["lb:ur_fleurs"] == pytest.approx(0.01)
    baseline = {key: value * 2 for key, value in parsed.items()}
    output = tmp_path / "lb.xlsx"
    report.build_workbook([("seed", baseline), ("cand", parsed)], output,
                          model_info={"cand": {"scoring_version": "VoxPopuli full 628; lb@7696cace21"}},
                          dataset_results={"cand": {"hy_fleurs": "/r/hy.jsonl"}})
    workbook = load_workbook(output)
    sheet = workbook["appendix"]
    assert sheet.cell(report.OPENML_LB_HEADER, 1).value == "OpenML-LB"
    labels = [sheet.cell(r, 1).value for r in range(report.OPENML_LB_START, report.LAST_ROW + 1)]
    assert labels[:3] == ["de_fleurs (LB)", "de_mcv (LB)", "de avg (LB)"]
    assert [lang for lang, _ in report.OPENML_LB_GROUPS] == [
        "de",
        "es",
        "fr",
        "hi",
        "hy",
        "it",
        "nl",
        "pt",
        "ur",
        "vi",
        "zh",
    ]
    assert {"hi avg (LB)", "hy avg (LB)", "ur avg (LB)", "vi avg (LB)", "zh avg (LB)"} <= set(labels)
    assert labels[-2:] == ["avg (LB)", "languages (LB)"]
    assert sheet.cell(report.OPENML_LB_COVERAGE, 3).value == "11/11"
    # Each language averages its datasets; avg (LB) averages all 11 language means.
    lang_means = [
        sum(candidate[ds] for ds in datasets) / len(datasets) for _, datasets in report.OPENML_LB_GROUPS
    ]
    assert len(lang_means) == 11
    assert sheet.cell(report.OPENML_LB_AVG, 3).value == pytest.approx(sum(lang_means) / len(lang_means))
    assert sheet.cell(report.OPENML_LB_AVG, 4).value == pytest.approx(0.5)
    assert sheet.cell(report.OPENML_LB_AVG, 1).fill == report.OVERALL_AVG_FILL
    # The legacy OpenML section is unchanged by lb_* inputs.
    assert sheet["C4"].value == 0.5
    # Headline sheet: leaderboard metrics first, legacy summaries beside them.
    assert workbook.sheetnames[0] == "headline"
    head = workbook["headline"]
    rows = {head.cell(r, 1).value: r for r in range(3, head.max_row + 1)}
    assert list(rows)[:2] == ["EN-LB7 avg", "ML-LB avg"]
    assert "OpenML avg (legacy)" in rows
    assert not {"EN avg (legacy, 9 sets)", *LIBRISPEECH} & rows.keys()
    assert head.cell(rows["ML-LB avg"], 3).value == pytest.approx(sheet.cell(report.OPENML_LB_AVG, 3).value)
    assert head.cell(rows["ML-LB avg"], 4).value == pytest.approx(0.5)  # WERR vs 2x baseline
    assert head.cell(rows["OpenML avg (legacy)"], 3).value == pytest.approx(0.5)
    old_means = [
        sum(candidate[ds] for ds in datasets) / len(datasets)
        for lang, datasets in report.OPENML_LB_GROUPS
        if lang not in {"zh", "hi", "ur"}
    ]
    assert head.cell(rows["ML-LB avg (old, 8 langs)"], 3).value == pytest.approx(sum(old_means) / 8)
    assert "cand 11/11" in head.cell(rows["ML-LB avg"], 5).value
    workbook.close()
    columns = report.read_existing_xlsx(output)
    assert columns[1][1] == pytest.approx(parsed)
    info, results = report.read_existing_metadata(output)
    assert info["cand"]["scoring_version"].startswith("VoxPopuli full")
    assert results["cand"] == {"hy_fleurs": "/r/hy.jsonl"}


def test_workbook_without_scoring_version_column_extends(report, tmp_path, monkeypatch):
    prior = tmp_path / "old.xlsx"
    report.build_workbook([("seed", {"ami_clean": 0.1}), ("first", {"ami_clean": 0.05})], prior,
                          model_info={"first": {"node": "n1"}})
    workbook = load_workbook(prior)
    workbook["model_info"].delete_cols(len(report.MODEL_INFO_HEADER))
    workbook.save(prior)
    workbook.close()
    info, _ = report.read_existing_metadata(prior)
    assert info["first"] == {"node": "n1"}


def test_headline_sheet_uses_lb7_without_legacy_english(report, tmp_path):
    baseline = {ds: a / 100 for ds, (a, _) in SUPPLIED.items()}
    candidate = {ds: b / 100 for ds, (_, b) in SUPPLIED.items()}
    output = tmp_path / "headline.xlsx"
    report.build_workbook([("base", baseline), ("cand", candidate)], output)
    workbook = load_workbook(output)
    head, sheet = workbook["headline"], workbook["appendix"]
    rows = {head.cell(r, 1).value: r for r in range(3, head.max_row + 1)}
    lb7 = list(report.OPENASR_AVG_DATASETS)
    assert not LIBRISPEECH & set(lb7) and len(lb7) == 7
    en_lb7 = sum(candidate[ds] for ds in lb7) / 7
    assert head.cell(rows["EN-LB7 avg"], 3).value == pytest.approx(en_lb7)
    base_lb7 = sum(baseline[ds] for ds in lb7) / 7
    assert head.cell(rows["EN-LB7 avg"], 4).value == pytest.approx(1 - en_lb7 / base_lb7)
    # The legacy English average and LibriSpeech rows were removed (2026-12-17).
    assert not {"EN avg (legacy, 9 sets)", *LIBRISPEECH} & rows.keys()
    assert "OpenEN" not in [row[0].value for row in sheet]
    assert head.cell(rows["OpenML avg (legacy)"], 3).value == pytest.approx(sheet["C28"].value)
    # No LB inputs: the ML-LB headline stays blank rather than borrowing legacy values.
    assert head.cell(rows["ML-LB avg"], 3).value is None
    assert head.cell(rows["EN-LB7 avg"], 1).fill == report.OVERALL_AVG_FILL
    workbook.close()
    # Extending reads the canonical sheets, not the headline sheet.
    assert report.read_existing_xlsx(output)[1][1] == pytest.approx(without_librispeech(candidate))


def test_openml_lb_partial_coverage_averages_available_languages(report, tmp_path):
    full = {report.LB_PREFIX + ds: 0.02 for _, datasets in report.OPENML_LB_GROUPS for ds in datasets}
    partial = {key: 0.04 for key in full if not key.endswith(("hy_fleurs", "hy_mcv", "ur_fleurs"))}
    partial["lb:zh_aishell1"] = 0.08  # zh mean = (0.04 + 0.08) / 2
    output = tmp_path / "partial.xlsx"
    report.build_workbook([("base", full), ("cand", partial)], output)
    workbook = load_workbook(output)
    sheet, head = workbook["appendix"], workbook["headline"]
    assert sheet.cell(report.OPENML_LB_COVERAGE, 2).value == "11/11"
    assert sheet.cell(report.OPENML_LB_COVERAGE, 3).value == "9/11"
    assert sheet.cell(report.OPENML_LB_AVG, 3).value == pytest.approx((8 * 0.04 + 0.06) / 9)
    # Matched-coverage WERR uses the 9 shared languages only.
    assert sheet.cell(report.OPENML_LB_AVG, 4).value == pytest.approx(1 - (8 * 0.04 + 0.06) / 9 / 0.02)
    rows = {head.cell(r, 1).value: r for r in range(3, head.max_row + 1)}
    assert "base 11/11; cand 9/11" in head.cell(rows["ML-LB avg"], 5).value
    workbook.close()


# Column A of the OpenML-LB section as written before the 11-language ML-LB,
# fixed here independently of the module's layout constants.
FORMER_LB_LABELS = [
    "de_fleurs (LB)", "de_mcv (LB)", "de avg (LB)",
    "es_fleurs (LB)", "es_mcv (LB)", "es_mls (LB)", "es avg (LB)",
    "fr_fleurs (LB)", "fr_mcv (LB)", "fr_mls (LB)", "fr avg (LB)",
    "hy_fleurs (LB)", "hy_mcv (LB)", "hy avg (LB)",
    "it_fleurs (LB)", "it_mcv (LB)", "it_mls (LB)", "it avg (LB)",
    "nl_fleurs (LB)", "nl_mcv (LB)", "nl_mls (LB)", "nl avg (LB)",
    "pt_fleurs (LB)", "pt_mls (LB)", "pt avg (LB)",
    "vi_fleurs (LB)", "vi_mcv (LB)", "vi avg (LB)",
    "avg (LB)",
    "zh_fleurs (LB)", "zh_aishell1 (LB)", "zh avg (LB)",
    "monsoon_hi_in (LB)",
    "ur_fleurs (LB)",
]  # fmt: skip


def test_extend_xlsx_reads_former_eight_language_lb_layout(report, tmp_path, monkeypatch):
    datasets = [label[: -len(" (LB)")] for label in FORMER_LB_LABELS if "avg" not in label]
    assert len(datasets) == 24
    old = {report.LB_PREFIX + ds: 0.01 + 0.001 * k for k, ds in enumerate(datasets)}
    seed = {"ami_clean": 0.1, "de_fleurs": 0.03, **{key: 2 * value for key, value in old.items()}}
    first = {"ami_clean": 0.08, "de_fleurs": 0.02, **old}
    prior = tmp_path / "prior.xlsx"
    report.build_workbook(
        [("seed", seed), ("first", first)],
        prior,
        model_info={"first": {"node": "n1"}},
        dataset_results={"first": {"hy_fleurs": "/r/hy.jsonl"}},
    )
    # Replace the OpenML-LB section with the historical layout and values.
    workbook = load_workbook(prior)
    sheet = workbook["appendix"]
    sheet.delete_rows(report.OPENML_LB_START, sheet.max_row - report.OPENML_LB_HEADER)
    assert sheet.cell(report.OPENML_LB_HEADER, 1).value == "OpenML-LB"
    for r, label in enumerate(FORMER_LB_LABELS, start=report.OPENML_LB_START):
        sheet.cell(r, 1, label)
        key = report.LB_PREFIX + label[: -len(" (LB)")]
        if key in old:
            sheet.cell(r, 2, seed[key])
            sheet.cell(r, 3, first[key])
    workbook.save(prior)
    workbook.close()

    candidate = tmp_path / "candidate.json"
    candidate.write_text(json.dumps({f"lb:{ds}": 0.01 for ds in datasets if ds != "ur_fleurs"}))
    output = tmp_path / "extended.xlsx"
    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT), "second", "--metrics", str(candidate),
        "--extend-xlsx", str(prior), "--out", str(output),
    ])  # fmt: skip
    assert report.main() == 0
    columns = report.read_existing_xlsx(output)
    assert [label for label, _ in columns] == ["seed", "first", "second"]
    assert columns[0][1] == pytest.approx(seed)
    assert columns[1][1] == pytest.approx(first)
    info, results = report.read_existing_metadata(output)
    assert info["first"] == {"node": "n1"}
    assert results["first"] == {"hy_fleurs": "/r/hy.jsonl"}
    workbook = load_workbook(output)
    sheet = workbook["appendix"]
    assert sheet.cell(report.OPENML_LB_AVG, 1).value == "avg (LB)"
    assert [sheet.cell(report.OPENML_LB_COVERAGE, c).value for c in (2, 3, 4)] == ["11/11", "11/11", "10/11"]
    assert sheet.cell(report.OPENML_LB_AVG, 4).value == pytest.approx(0.01)
    workbook.close()


CORAAL_SUBSET_NAMES = ["ATL", "DCA", "DCB", "DTA", "LES", "PRV", "ROC", "VLD"]
SUBSETS = {f"coraal_{s}": 0.10 + 0.01 * k for k, s in enumerate(CORAAL_SUBSET_NAMES)}
SUBSET_MEAN = sum(SUBSETS.values()) / 8


@pytest.mark.parametrize(
    "lines, expected",
    [
        # coraal/p_err is the pooled WER, coraal/macro_p_err the macro.
        (
            ["val-core/coraal/p_err/mean@1:0.12", "val-core/coraal/macro_p_err/mean@1:0.13"],
            {"coraal": 0.13, "coraal_pooled": 0.12},
        ),
        # Without macro_p_err (incomplete coverage or an unknown subset id) CORAAL has no macro.
        (["val-core/coraal/p_err/mean@1:0.12"], {"coraal_pooled": 0.12}),
        (["val-core/coraal/macro_p_err/mean@1:0.13"], {"coraal": 0.13}),
        (["val-aux/coraal/p_err/mean@1:0.11", "val-core/coraal/p_err/mean@1:0.12"], {"coraal_pooled": 0.12}),
    ],
)
def test_coraal_log_resolution(report, lines, expected):
    assert report.parse_wer_lines("\n".join(lines + ["val-core/openlong/macro_p_err/mean@1:0.5"])) == expected


def test_logged_openlong_macro_is_checked_against_lf_mean(report, capsys):
    lines = [
        "val-core/earnings21/p_err/mean@1:0.1",
        "val-core/earnings22/p_err/mean@1:0.2",
        "val-core/coraal/macro_p_err/mean@1:0.3",
    ]
    parsed = report.parse_wer_lines("\n".join(lines + ["val-core/openlong/macro_p_err/mean@1:0.2"]))
    assert parsed == {"earnings21": 0.1, "earnings22": 0.2, "coraal": 0.3}
    assert capsys.readouterr().err == ""
    report.parse_wer_lines("\n".join(lines + ["val-core/openlong/macro_p_err/mean@1:0.25"]))
    assert "differs from the recomputed LF mean" in capsys.readouterr().err


def test_coraal_subsets_and_aliases_from_logs(report):
    text = "\n".join(
        [f"val-aux/{key}/p_err/mean@1:{value}" for key, value in SUBSETS.items()]
        + [
            "val-core/coraal_atl/p_err/mean@1:0.5",
            "val-core/coraal_u2/p_err/mean@1:0.6",
            "val-core/openlong/macro_p_err/mean@1:0.3",
        ]
    )
    parsed = report.parse_wer_lines(text)
    assert {key: parsed[key] for key in SUBSETS} == SUBSETS
    # Region-only and U2 aliases keep their own lower-case names; they are not CORAAL subsets.
    assert parsed["coraal_atl"] == 0.5 and parsed["coraal_u2"] == 0.6
    assert "coraal" not in parsed and "openlong" not in parsed


def test_coraal_macro_is_never_derived_from_subsets(report):
    # Eight subset values alone never make a macro: the scorer may have withheld it.
    assert report.coraal_macro(SUBSETS) is None
    assert report.coraal_macro({**SUBSETS, "coraal": SUBSET_MEAN}) == pytest.approx(SUBSET_MEAN)
    assert report.coraal_macro({"coraal": 0.2, "coraal_ATL": 0.1}) == 0.2
    partial = {key: value for key, value in SUBSETS.items() if key != "coraal_DCA"}
    assert report.coraal_macro({**partial, "coraal_pooled": 0.11}) is None
    with pytest.raises(ValueError, match="coraal_pooled"):
        report.coraal_macro({**SUBSETS, "coraal": 0.5})


def test_lf_missing_subset_is_marked_and_never_uses_pooled(report, tmp_path):
    partial = {key: value for key, value in SUBSETS.items() if key != "coraal_DCA"}
    output = tmp_path / "lf.xlsx"
    report.build_workbook(
        [
            ("base", {"earnings21": 0.10, "earnings22": 0.20, **SUBSETS, "coraal": SUBSET_MEAN, "coraal_pooled": 0.11}),
            ("cand", {"earnings21": 0.05, "earnings22": 0.10, **partial, "coraal_pooled": 0.05}),
        ],
        output,
    )
    workbook = load_workbook(output)
    lf = workbook["LF"]
    coraal, avg = row_of(lf, "coraal (macro)"), row_of(lf, "avg (LF)")
    assert lf.cell(coraal, 2).value == pytest.approx(SUBSET_MEAN)
    assert lf.cell(coraal, 3).value is None and lf.cell(coraal, 4).value is None
    assert lf.cell(row_of(lf, "coraal_DCA"), 3).value is None
    assert lf.cell(row_of(lf, "coraal_ATL"), 4).value == f"=1-C{row_of(lf, 'coraal_ATL')}/B{row_of(lf, 'coraal_ATL')}"
    assert lf.cell(avg, 3).value == pytest.approx(0.075)
    assert lf.cell(avg, 4).value == pytest.approx(0.5)  # matched coverage: Earnings21/22 only
    assert lf.cell(row_of(lf, "datasets"), 3).value == "2/3 (CORAAL macro missing: no DCA)"
    head = workbook["headline"]
    rows = {head.cell(r, 1).value: r for r in range(3, head.max_row + 1)}
    assert list(rows)[:3] == ["EN-LB7 avg", "ML-LB avg", "LF avg"]
    assert head.cell(rows["LF avg"], 3).value == pytest.approx(0.075)
    assert "cand 2/3 (CORAAL macro missing: no DCA)" in head.cell(rows["LF avg"], 5).value
    assert head.cell(rows["LF avg (legacy, pooled CORAAL)"], 3).value == pytest.approx(0.2 / 3)
    assert workbook["appendix"]["C32"].value == pytest.approx(0.05)
    workbook.close()


def test_main_tables_layout_and_notes(report, tmp_path):
    base = {
        **{ds: 0.04 for ds in report.OPENASR_AVG_DATASETS},
        **{report.LB_PREFIX + ds: 0.02 for _, group in report.OPENML_LB_GROUPS for ds in group},
        "earnings21": 0.1,
        "earnings22": 0.1,
        **SUBSETS,
        "coraal": SUBSET_MEAN,
    }
    cand = {key: value / 2 for key, value in base.items()}
    output = tmp_path / "main.xlsx"
    report.build_workbook([("base", base), ("cand", cand)], output)
    workbook = load_workbook(output)
    assert workbook.sheetnames[:5] == ["headline", "EN-LB7", "ML-LB", "LF", "appendix"]
    en = workbook["EN-LB7"]
    assert [en.cell(r, 1).value for r in range(3, 11)] == report.OPENASR_AVG_DATASETS + ["avg (EN-LB7)"]
    assert en.cell(10, 4).value == pytest.approx(0.5)
    assert not LIBRISPEECH & {row[0].value for row in en}
    ml = workbook["ML-LB"]
    labels = [ml.cell(r, 1).value for r in range(3, ml.max_row + 1)]
    expected = [x for lang, group in report.OPENML_LB_GROUPS for x in group + [f"{lang} avg"]]
    assert labels[: len(expected) + 2] == expected + ["avg (ML-LB, 11 langs)", "languages"]
    hy = row_of(ml, "hy avg")
    assert ml.cell(hy, 3).value == pytest.approx(0.01) and ml.cell(hy, 1).fill == report.LANG_AVG_FILL
    assert ml.cell(row_of(ml, "languages"), 3).value == "11/11"
    lf = workbook["LF"]
    labels = [lf.cell(r, 1).value for r in range(3, 16)]
    assert labels == ["earnings21", "earnings22", *SUBSETS, "coraal (macro)", "avg (LF)", "datasets"]
    assert lf.cell(row_of(lf, "avg (LF)"), 2).value == pytest.approx((0.2 + SUBSET_MEAN) / 3)
    notes = " ".join(str(row[0].value) for row in lf.iter_rows(min_row=16) if row[0].value)
    assert "Smart VAD" in notes and "30 s" in notes and "never replaced by the pooled" in notes
    head = workbook["headline"]
    assert [head.cell(r, 1).value for r in range(3, 7)] == ["EN-LB7 avg", "ML-LB avg", "LF avg", "Legacy (appendix)"]
    for r, sheet, row in ((3, en, 10), (4, ml, row_of(ml, "avg (ML-LB, 11 langs)")), (5, lf, row_of(lf, "avg (LF)"))):
        assert head.cell(r, 2).value == pytest.approx(sheet.cell(row, 2).value)
        assert head.cell(r, 4).value == pytest.approx(0.5)
    workbook.close()
    # Extending reads the English sets, CORAAL subsets and macro back from the main tables.
    columns = report.read_existing_xlsx(output)
    assert columns[1][1] == pytest.approx(cand)


def test_former_pooled_coraal_row_reads_as_pooled(report, tmp_path):
    prior = tmp_path / "former.xlsx"
    columns = [("seed", {"ami_clean": 0.05, "librispeech-clean": 0.01, "earnings21": 0.1, "coraal_pooled": 0.12})]
    report.build_workbook(columns, prior)
    workbook = to_former_layout(report, prior, columns)
    workbook["openasr"]["A43"] = "coraal"  # label before the LF/macro split
    workbook.save(prior)
    workbook.close()
    # The former English block is read (LibriSpeech dropped) and its CORAAL row is pooled.
    expected = {"ami_clean": 0.05, "earnings21": 0.1, "coraal_pooled": 0.12}
    assert report.read_existing_xlsx(prior) == [("seed", expected)]


def test_html_renderer_uses_main_tables_and_pairwise_gains(report, tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("render_openasr_html", SCRIPT.with_name("render_openasr_html.py"))
    render = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(render)
    base = {
        "ami_clean": 0.10,
        "lb:de_fleurs": 0.04,
        "earnings21": 0.10,
        "earnings22": 0.10,
        **SUBSETS,
        "coraal": SUBSET_MEAN,
        "coraal_pooled": 0.2,
        "de_fleurs": 0.05,
    }
    columns = [
        ("seed", base),
        ("mid", {k: v * 0.9 for k, v in base.items()}),
        ("last", {k: v * 0.8 for k, v in base.items() if k not in {"coraal_ATL", "coraal"}}),
    ]
    output = tmp_path / "three.xlsx"
    report.build_workbook(columns, output)
    page = render.render(output, "OpenASR test")
    for text in (
        "EN-LB7 avg",
        "ML-LB avg",
        "LF avg",
        "LF (WER)",
        "ML-LB (lb_p_err)",
        "coraal (macro)",
        "A → B",
        "A → C",
        "B → C",
        "Smart VAD",
        "A = seed",
    ):
        assert text in page
    assert "+10.00%" in page and "OpenML legacy" not in page
    assert "OpenML legacy" in render.render(output, "OpenASR test", appendix=True)
    # C lacks a CORAAL subset: no CORAAL macro, so LF gains use Earnings21/22 only (+20%).
    assert render.row_gain(
        "total", report.LF_GROUPS, columns[0][1], report.read_existing_xlsx(output)[2][1]
    ) == pytest.approx(0.2)
    # The shown "A → C" WERs use the same matched coverage as the gain (A's full LF avg is 11.17%).
    lf_a, lf_c, lf_gain = render.matched_pair(
        "total", report.LF_GROUPS, columns[0][1], report.read_existing_xlsx(output)[2][1]
    )
    assert (lf_a, lf_c, lf_gain) == (pytest.approx(0.10), pytest.approx(0.08), pytest.approx(0.2))
    assert "11.17% → 8.00%" not in page
    out = tmp_path / "page.html"
    monkeypatch.setattr(sys, "argv", ["render", str(output), "--out", str(out), "--pairs", "B:C"])
    assert render.main() == 0
    assert "B → C" in out.read_text() and "A → B" not in out.read_text()


def test_metrics_json_requires_explicit_coraal_name(report, tmp_path):
    path = tmp_path / "metrics.json"
    # Older JSON stored the pooled CORAAL WER under "coraal": a bare name is refused.
    path.write_text(json.dumps({"earnings21": 0.1, "coraal": 0.12}))
    with pytest.raises(ValueError, match="ambiguous"):
        report.load_metrics_json(path)
    path.write_text(json.dumps({"earnings21": 0.1, "coraal_macro": 0.13, "coraal_pooled": 0.12}))
    assert report.load_metrics_json(path) == {"earnings21": 0.1, "coraal": 0.13, "coraal_pooled": 0.12}
    path.write_text(json.dumps({"schema_version": 2, "coraal": 0.13}))
    assert report.load_metrics_json(path) == {"coraal": 0.13}
    path.write_text(json.dumps({"schema_version": 1, "coraal_macro": 0.13}))
    with pytest.raises(ValueError, match="schema_version"):
        report.load_metrics_json(path)
    path.write_text(json.dumps({"schema_version": 2, "coraal": 0.13, "coraal_macro": 0.14}))
    with pytest.raises(ValueError, match="conflicting"):
        report.load_metrics_json(path)


def test_scorer_withheld_coraal_macro_stays_missing_through_xlsx_and_html(report, tmp_path, caplog):
    sys.path.insert(0, str(Path(__file__).parents[4] / "plugins/phimm/src"))
    try:
        scoring = pytest.importorskip("recipe.phimm.agentic.scoring")
    finally:
        sys.path.pop(0)
    subsets = ["ATL", "DCA", "DCB", "DTA", "LES", "PRV", "ROC", "VLD"]
    details = [json.dumps({"extra_info": {"id": f"coraal_{s}_test"}}) for s in subsets]
    # All eight subsets are scored, plus one CORAAL row whose id has no subset.
    sources = ["coraal"] * 9 + ["earnings21", "earnings22"]
    rows = {
        "n_err": [1] * 9 + [1, 2],
        "n_ref": [10] * 9 + [10, 10],
        "asr_detail": details + [json.dumps({"extra_info": {"id": "coraal_UNKNOWN_test"}}), None, None],
    }
    metrics = scoring.aggregate_error_rates(sources, rows)
    assert "val-core/coraal/macro_p_err/mean@1" not in metrics  # the scorer fails closed
    assert "1 unknown rows" in caplog.text
    log = "\n".join(f"{key}:{value}" for key, value in metrics.items())
    parsed = report.parse_wer_lines(log)
    assert "coraal" not in parsed and all(parsed[f"coraal_{s}"] == 0.1 for s in subsets)
    seed = {"earnings21": 0.2, "earnings22": 0.4, "coraal": 0.2, "coraal_pooled": 0.2}
    output = tmp_path / "withheld.xlsx"
    report.build_workbook([("seed", seed), ("cand", parsed)], output)
    workbook = load_workbook(output)
    lf = workbook["LF"]
    assert lf.cell(row_of(lf, "coraal (macro)"), 3).value is None
    assert lf.cell(row_of(lf, "datasets"), 3).value == "2/3 (CORAAL macro missing)"
    assert lf.cell(row_of(lf, "avg (LF)"), 4).value == pytest.approx(0.5)  # Earnings21/22 only
    workbook.close()
    spec = importlib.util.spec_from_file_location("render_openasr_html", SCRIPT.with_name("render_openasr_html.py"))
    render = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(render)
    page = render.render(output, "withheld")
    assert "30.00% → 15.00%" in page and "+50.00%" in page


def test_intermediate_appendix_with_openen_block_is_rejected(report, tmp_path, monkeypatch):
    # Unmerged PR #22 revisions (e.g. 93a68e5) wrote an "appendix" sheet that kept the OpenEN block
    # in rows 3-13. That layout is not supported: it must fail clearly instead of misreading rows.
    prior = tmp_path / "intermediate.xlsx"
    columns = [("seed", {"ami_clean": 0.05, "earnings21": 0.1, "coraal_pooled": 0.12})]
    report.build_workbook(columns, prior)
    workbook = to_former_layout(report, prior, columns)
    workbook["openasr"].title = "appendix"
    workbook.save(prior)
    workbook.close()
    with pytest.raises(ValueError, match="unsupported intermediate layout"):
        report.read_existing_xlsx(prior)
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"earnings21": 0.09}))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "next",
            "--metrics",
            str(metrics),
            "--extend-xlsx",
            str(prior),
            "--out",
            str(tmp_path / "out.xlsx"),
        ],
    )
    with pytest.raises(ValueError, match="rebuild the report"):
        report.main()
    # The pre-2026-12-17 "openasr" layout and the current layout still read as before.
    former = tmp_path / "former.xlsx"
    report.build_workbook(columns, former)
    to_former_layout(report, former, columns).save(former)
    current = tmp_path / "current.xlsx"
    report.build_workbook(columns, current)
    assert report.read_existing_xlsx(former) == report.read_existing_xlsx(current) == columns
