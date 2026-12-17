# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""Share upstream English evaluation without replacing training reward scoring."""

import hashlib
import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from recipe.phimm.agentic.scoring import CORAAL_SUBSETS, aggregate_error_rates, coraal_subset, score_response
from recipe.phimm.reward.asr_eval import measure_openasr_en_wer
from recipe.phimm.utils.open_asr_normalizer.eval_utils import measure_wer


def test_upstream_spelling_and_compounds():
    assert measure_openasr_en_wer("ok", "okay")["normalized_hyp"] == "okay"
    assert measure_openasr_en_wer("ok", "okay")["n_err"] == 0
    for reference, hypothesis in (("cash flow", "cashflow"), ("cashflow", "cash flow")):
        counts = measure_openasr_en_wer(hypothesis, reference)
        assert counts["n_err"] == 0
        assert counts["wer"] == 0
        assert counts["n_ref"] == len(counts["normalized_ref"].split())
    assert measure_openasr_en_wer("cashflow wrong", "cash flow right")["n_err"] == 1


def test_keyword_counts_use_exact_upstream_normalized_pair(monkeypatch):
    from recipe.phimm.reward import asr_measure
    from recipe.phimm.reward.asr_eval import openasr_en_eval

    original = asr_measure.compute_kw_score
    calls = []

    def record(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(asr_measure, "compute_kw_score", record)
    result = openasr_en_eval("Call 212-555-0100.", "Call 212-555-0100.", extra_info={"keywords": ["212-555-0100"]})
    assert calls[0]["text_norm"] == "identity"
    assert calls[0]["normalized_pair"] == ("call 212 555 100", "call 212 555 100")
    assert calls[0]["keywords"] == ["212 555 100"]
    assert result["nb_ref"] == 3
    assert result["nb_err"] == 0
    assert result["keyword"] == result["word_kw"] == 1


@pytest.mark.parametrize("reference", ["", "[noise]", "ahem", "ignore time segment in scoring"])
def test_normalized_empty_reference_is_filtered_like_upstream(reference):
    result = measure_openasr_en_wer("word", reference)
    assert result["n_ref"] == result["n_err"] == result["n_ins"] == result["n_del"] == result["n_sub"] == 0


@pytest.mark.parametrize(
    "source",
    [
        "earnings21",
        "earnings22",
        "coraal",
        "ls_clean",
        "ami_clean",
        "earnings21_u2",
        "coraal_u2",
        "coraal_atl",
        "voice_code_bench",
    ],
)
def test_short_and_long_english_sources_share_registered_scorer(source):
    config_dir = Path(__file__).parents[1] / "src/recipe/phimm/config"
    config = OmegaConf.merge(
        OmegaConf.load(config_dir / "reward/asr.yaml"), OmegaConf.load(config_dir / "v2611_dev/base.yaml")
    )
    assert config.reward_map[source] == "val_openasr_en"
    assert config.rewards.val_openasr_en.name == "openasr_en_eval"
    row = {"data_source": source, "reward_model": {"ground_truth": "okay cash flow"}, "extra_info": {"language": None}}
    result = score_response(config, row, ["ok cashflow"])
    assert result["n_err"] == 0
    assert result["n_ref"] == 3
    assert {"score", "wer", "n_err", "n_ref", "nb_err", "nb_ref"} <= result.keys()


def test_explicit_training_mapping_wins_over_english_prefix(monkeypatch):
    from recipe.phimm.agentic import scoring

    config = {
        "reward_map": {"coraal": "val_openasr_en", "coraal_train": "train"},
        "rewards": {
            "val_openasr_en": {"path": "unused", "name": "openasr_en_eval"},
            "train": {"path": "unused", "name": "asr_vote"},
        },
    }
    monkeypatch.setattr(scoring, "load_score_function", lambda path, name: lambda **kwargs: name)
    row = {"data_source": "coraal_train", "reward_model": {"ground_truth": "text"}}
    assert score_response(config, row, "text") == "asr_vote"
    row["data_source"] = "unknown"
    with pytest.raises(ValueError, match="No scorer"):
        score_response(config, row, "text")


@pytest.mark.parametrize(
    "source",
    [
        "Earnings21-u2-new",
        "CORAAL-reference-context",
        "ls-clean-new",
        "ami-clean-new",
        "earnings21_train",
        "ls_clean_fr",
        "monsoon_en_in_hi",
        "ami_de",
        "earning_ja",
        "ls_clean_train",
    ],
)
def test_unmapped_sources_are_rejected(source):
    from recipe.phimm.tools.openlong_rescore import scoring_config

    row = {"data_source": source, "reward_model": {"ground_truth": "text"}}
    with pytest.raises(ValueError, match="No scorer"):
        score_response(scoring_config(), row, "text")


def test_saved_rescoring_uses_registry_and_response_parsing(monkeypatch):
    from recipe.phimm.tools import openlong_rescore as tool

    calls = []
    original = tool.score_response

    def record(*args, **kwargs):
        calls.append(args[1]["data_source"])
        return original(*args, **kwargs)

    monkeypatch.setattr(tool, "score_response", record)
    result = tool.score_saved_row(
        (
            "earnings21",
            json.dumps(
                {
                    "output": "<src=en><tgt=en>\n<TXT>ok cashflow</TXT>",
                    "gts": "okay cash flow",
                    "asr_detail": {},
                }
            ),
        )
    )
    assert calls == ["earnings21"]
    assert result["n_err"] == 0
    assert result["n_ref"] == 3


@pytest.mark.parametrize("metric", ["p_err", "macro_p_err"])
def test_baseline_compares_matching_aggregation_only(metric):
    from recipe.phimm.agentic.scoring import baseline_error_rates

    metrics = aggregate_error_rates(["coraal"] * 8, coraal_rows())
    baseline = {"suites": {"suite": {"metric": metric, "rates": {"coraal": 0.2}}}}
    result = baseline_error_rates(metrics, baseline)
    # CORAAL p_err is the macro; macro_p_err is the same value, never the pooled 1/701.
    assert result[f"val-core/suite/{metric}/mean@1"] == 1 / 8
    assert result[f"val-aux/coraal/{metric}_rr/mean@1"] == 1 - (1 / 8) / 0.2
    # Incomplete subset coverage emits no CORAAL p_err, so no suite mean is reported.
    incomplete = aggregate_error_rates(["coraal"] * 7, {key: values[:7] for key, values in coraal_rows().items()})
    assert "val-core/suite/" + metric + "/mean@1" not in baseline_error_rates(incomplete, baseline)


def test_legacy_normalizer_is_kept_and_eval_scorer_is_unchanged():
    from recipe.phimm.reward.asr_metrics import normalize_text

    assert normalize_text("ahem", name="openasr_en_legacy") == "ahem"
    assert normalize_text("ahem", name="openasr_en") == ""
    assert measure_openasr_en_wer("ahem", "")["normalized_hyp"] == ""
    assert measure_wer("cashflow wrong", "cash flow right")["n_err"] == 3
    assert measure_openasr_en_wer("cashflow wrong", "cash flow right")["n_err"] == 1


def test_sft_audit_uses_the_same_registered_dispatch(monkeypatch):
    from recipe.phimm.agentic import scoring
    from recipe.phimm.sft.full_eval_audit import rescore

    calls = []
    monkeypatch.setattr(scoring, "score_response", lambda *args, **kwargs: calls.append(kwargs))
    rescore({}, "earnings21", {"gts": "reference"}, ["response"])
    assert calls == [{}]


def test_sft_audit_snapshots_nested_upstream_normalizers():
    from recipe.phimm.sft.full_eval_audit import scoring_snapshot

    paths = scoring_snapshot()["scoring_module_sha256"]
    for filename in ("normalizer.py", "english_abbreviations.py"):
        assert any(path.endswith(f"/open_asr_normalizer/upstream/{filename}") for path in paths)


def coraal_rows():
    return {
        "n_err": [1] + [0] * 7,
        "n_ref": [1] + [100] * 7,
        "asr_detail": [json.dumps({"extra_info": {"id": f"coraal_{subset}_test-file"}}) for subset in CORAAL_SUBSETS],
    }


def test_coraal_macro_and_subsets_preserve_pooled():
    rows = coraal_rows()
    rows["n_err"] += [1, 2]
    rows["n_ref"] += [10, 10]
    rows["asr_detail"] += [None, None]
    metrics = aggregate_error_rates(["coraal"] * 8 + ["earnings21", "earnings22"], rows)
    assert metrics["val-core/coraal/p_err/mean@1"] == 1 / 8
    assert metrics["val-core/coraal/macro_p_err/mean@1"] == 1 / 8
    assert metrics["val-aux/coraal/pooled_p_err/mean@1"] == 1 / 701
    for subset, expected in zip(CORAAL_SUBSETS, [1] + [0] * 7, strict=True):
        assert metrics[f"val-aux/coraal_{subset}/p_err/mean@1"] == expected
    openlong = (0.1 + 0.2 + 1 / 8) / 3
    assert metrics["val-core/openlong/p_err/mean@1"] == pytest.approx(openlong)
    assert metrics["val-core/openlong/macro_p_err/mean@1"] == metrics["val-core/openlong/p_err/mean@1"]
    assert_removed_metrics_absent(metrics)


def assert_removed_metrics_absent(metrics):
    removed = {
        "val-aux/openlong/pooled_p_err/mean@1",
        "val-aux/openlong/pooled_coraal_p_err/mean@1",
    }
    assert not removed.intersection(metrics)


def no_coraal_or_openlong_p_err(metrics):
    return not {
        "val-core/coraal/p_err/mean@1",
        "val-core/coraal/macro_p_err/mean@1",
        "val-core/openlong/p_err/mean@1",
        "val-core/openlong/macro_p_err/mean@1",
    }.intersection(metrics)


def test_incomplete_or_unknown_coraal_only_reports_pooled(caplog):
    rows = coraal_rows()
    sources = ["coraal"] * 7 + ["earnings21", "earnings22"]
    partial = {key: values[:7] + [None, None] for key, values in rows.items()}
    partial["n_err"][7:], partial["n_ref"][7:] = [1, 2], [10, 10]
    metrics = aggregate_error_rates(sources, partial)
    assert no_coraal_or_openlong_p_err(metrics)
    assert metrics["val-aux/coraal/pooled_p_err/mean@1"] == 1 / 601
    assert metrics["val-aux/coraal_ATL/p_err/mean@1"] == 1
    assert "missing subsets: ['VLD']" in caplog.text
    rows["asr_detail"][0] = json.dumps({"extra_info": {"id": "coraal_UNKNOWN_test-file"}})
    metrics = aggregate_error_rates(["coraal"] * 8, rows)
    assert no_coraal_or_openlong_p_err(metrics)
    assert metrics["val-aux/coraal/pooled_p_err/mean@1"] == 1 / 701
    assert "1 unknown rows" in caplog.text and "val-aux/coraal/pooled_p_err" in caplog.text


@pytest.mark.parametrize(
    ("info", "expected"),
    [
        ({"id": "coraal_DCA_test-00021-of-00022_0"}, "DCA"),
        ({"id": "coraal_dca_test-parent"}, "DCA"),
        ({"subset": "dca"}, None),
        ({"id": "other-parent-id", "parent_audio_path": "az://data/coraal/DCA/test-0/audio/0.wav"}, None),
        ({"audio_path": ["az://data/coraal/DCA/test-0/audio.zip!68:123#0:2"]}, None),
        ({"id": "coraal_UNKNOWN_test-file"}, None),
        ({"id": None}, None),
    ],
)
def test_coraal_subset_uses_only_id(info, expected):
    assert coraal_subset({"extra_info": info}) == expected


def test_unrecognized_coraal_metadata_never_crashes_validation(caplog):
    metrics = aggregate_error_rates(
        ["coraal", "earnings21", "earnings22"],
        {"n_err": [1, 1, 1], "n_ref": [10, 10, 10], "asr_detail": [None, None, None]},
    )
    assert no_coraal_or_openlong_p_err(metrics)
    assert metrics["val-aux/coraal/pooled_p_err/mean@1"] == 0.1
    assert_removed_metrics_absent(metrics)
    assert "unknown rows" in caplog.text


def test_openlong_aliases_keep_separate_metrics():
    metrics = aggregate_error_rates(
        ["earnings21_u2", "coraal_u2", "coraal_atl"], {"n_err": [1, 2, 3], "n_ref": [10, 10, 10]}
    )
    assert metrics["val-core/earnings21_u2/p_err/mean@1"] == 0.1
    assert metrics["val-core/coraal_u2/p_err/mean@1"] == 0.2
    assert metrics["val-core/coraal_atl/p_err/mean@1"] == 0.3
    assert "val-core/openlong/p_err/mean@1" not in metrics
    assert not [key for key in metrics if "pooled" in key or "macro" in key]


def test_coraal_audit_checks_pooled_not_macro(tmp_path, monkeypatch):
    from recipe.phimm.sft import full_eval_audit as audit

    extras = coraal_rows()
    rows = [
        {
            "id": f"coraal_{subset}_test-file",
            "data_source": "coraal",
            "gts": "reference",
            "output": "hypothesis",
            "n_err": extras["n_err"][index],
            "n_ref": extras["n_ref"][index],
        }
        for index, subset in enumerate(CORAAL_SUBSETS)
    ]
    baseline = tmp_path / "baseline.jsonl"
    baseline.write_text("".join(json.dumps(row) + "\n" for row in rows))
    reference = {
        "source": "coraal",
        "uri": str(baseline),
        "sha256": hashlib.sha256(baseline.read_bytes()).hexdigest(),
        "segments": 8,
        "inactive_child_rows": 0,
        "n_err": 1,
        "n_ref": 701,
    }
    candidate = tmp_path / "val_data_gen/coraal/0.jsonl"
    candidate.parent.mkdir(parents=True)
    candidate.write_text(
        "".join(
            json.dumps(
                {
                    **row,
                    "step": 0,
                    "asr_detail": {"extra_info": row, "asr_segments": [{}], "segment_outputs": ["hypothesis"]},
                }
            )
            + "\n"
            for row in rows
        )
    )
    current = {
        "coraal": {
            "source": str(baseline),
            "sha256": reference["sha256"],
            "coverage_sha256": audit.coverage_hash(audit.Counter(audit.identity(row) for row in rows)),
            "current_scorer": {"n_err": 1, "n_ref": 701, "value": 1 / 701, "groups": 8},
        }
    }
    monkeypatch.setattr(audit, "rescore", lambda config, name, row, outputs, info: info)
    settings = {"candidate": True, "rescore_baseline": False, "candidate_root": str(tmp_path)}
    metrics = {"metrics": aggregate_error_rates(["coraal"] * 8, extras)}
    assert metrics["metrics"]["val-core/coraal/p_err/mean@1"] == 1 / 8
    result = audit.audit_one(reference, "OpenLong", settings, {}, metrics, current)
    assert result["candidate_status"] == "AUDITED"
    assert result["candidate"]["logged_metric_key"] == "val-aux/coraal/pooled_p_err/mean@1"
    assert result["candidate"]["logged_value"] == 1 / 701
    # Runs before the macro switch logged the pooled WER as val-core/coraal/p_err.
    old = {"metrics": {"val-core/coraal/p_err/mean@1": 1 / 701}}
    result = audit.audit_one(reference, "OpenLong", settings, {}, old, current)
    assert result["candidate_status"] == "AUDITED"
    assert result["candidate"]["logged_metric_key"] == "val-core/coraal/p_err/mean@1"
    metrics["metrics"]["val-aux/coraal/pooled_p_err/mean@1"] = 1 / 8
    assert audit.audit_one(reference, "OpenLong", settings, {}, metrics, current)["candidate_status"] == "MISMATCH"


def test_rescore_cli_preserves_pooled_results_without_macro(monkeypatch, capsys):
    import sys

    from recipe.phimm.tools import openlong_rescore as tool

    metrics = aggregate_error_rates(
        ["earnings21", "earnings22", "coraal"],
        {"n_err": [1, 2, 3], "n_ref": [10, 10, 10]},
    )
    monkeypatch.setattr(tool, "rescore", lambda *args: metrics)
    monkeypatch.setattr(sys, "argv", ["openlong_rescore", "unused", "first", "second"])
    tool.main()
    results = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["run"] for row in results] == ["first", "second"]
    for row in results:
        # Without CORAAL subset ids there is no macro, so only the pooled comparison remains.
        assert row["three_corpus_mean_percent"] == {"pooled_coraal_p_err": pytest.approx(20)}
        assert row["wer_percent"]["val-aux/coraal/pooled_p_err/mean@1"] == 30
        assert "val-core/coraal/p_err/mean@1" not in row["wer_percent"]
        assert_removed_metrics_absent(row["wer_percent"])
    rows = coraal_rows()
    rows["n_err"] += [1, 2]
    rows["n_ref"] += [10, 10]
    rows["asr_detail"] += [None, None]
    metrics = aggregate_error_rates(["coraal"] * 8 + ["earnings21", "earnings22"], rows)
    monkeypatch.setattr(tool, "rescore", lambda *args: metrics)
    monkeypatch.setattr(sys, "argv", ["openlong_rescore", "unused", "full"])
    tool.main()
    row = json.loads(capsys.readouterr().out)
    assert row["three_corpus_mean_percent"] == {
        "p_err": pytest.approx((0.1 + 0.2 + 1 / 8) / 3 * 100),
        "pooled_coraal_p_err": pytest.approx((0.1 + 0.2 + 1 / 701) / 3 * 100),
    }


def test_ml_rescore_keeps_coraal_ids_for_saved_macro():
    from recipe.phimm.tools.openasr_ml_rescore import rescore_line

    rows = coraal_rows()
    saved = []
    for index, detail in enumerate(rows["asr_detail"]):
        line = json.dumps(
            {
                "asr_data_source": "coraal",
                "n_err": rows["n_err"][index],
                "n_ref": rows["n_ref"][index],
                "asr_detail": detail,
                "output": "x",
                "gts": "y",
            }
        )
        source, counts, new = rescore_line(line)
        assert (source, new) == ("coraal", None)
        saved.append(counts)
    metrics = aggregate_error_rates(["coraal"] * 8, {key: [row[key] for row in saved] for key in saved[0]})
    assert metrics["val-core/coraal/p_err/mean@1"] == 1 / 8
    assert metrics["val-aux/coraal/pooled_p_err/mean@1"] == 1 / 701


@pytest.mark.parametrize("missing", ["earnings21", "earnings22", "coraal"])
def test_openlong_macro_requires_all_three_corpora(missing):
    rows = coraal_rows()
    sources = ["coraal"] * 8 + ["earnings21", "earnings22"]
    rows["n_err"] += [1, 2]
    rows["n_ref"] += [10, 10]
    rows["asr_detail"] += [None, None]
    indices = [index for index, source in enumerate(sources) if source != missing]
    metrics = aggregate_error_rates(
        [sources[index] for index in indices],
        {key: [values[index] for index in indices] for key, values in rows.items()},
    )
    assert "val-core/openlong/macro_p_err/mean@1" not in metrics
    assert "val-core/openlong/p_err/mean@1" not in metrics
    assert_removed_metrics_absent(metrics)


@pytest.mark.parametrize("metric", ["p_err", "macro_p_err"])
def test_openlong_macro_baseline_uses_matching_metric(metric):
    from recipe.phimm.agentic.scoring import baseline_error_rates

    metrics = {"val-core/openlong/p_err/mean@1": 0.1, "val-core/openlong/macro_p_err/mean@1": 0.1}
    baseline = {"suites": {"suite": {"metric": metric, "rates": {"openlong": 0.2}}}}
    result = baseline_error_rates(metrics, baseline)
    assert result[f"val-aux/openlong/{metric}_rr/mean@1"] == 0.5
    assert result[f"val-core/suite/{metric}/mean@1"] == 0.1
