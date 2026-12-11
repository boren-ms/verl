"""Keep OpenLong upstream evaluation separate from legacy reward scoring."""

import json

import pytest

from recipe.phimm.agentic.scoring import CORAAL_SUBSETS, aggregate_error_rates, score_response
from recipe.phimm.utils.open_asr_normalizer.eval_utils import measure_wer
from recipe.phimm.utils.open_asr_normalizer.openlong import measure_openlong_wer, normalize_openlong_for_wer


def test_upstream_spelling_and_compounds():
    assert normalize_openlong_for_wer("ok", "okay") == ("okay", "okay")
    for reference, hypothesis in (("cash flow", "cashflow"), ("cashflow", "cash flow")):
        counts = measure_openlong_wer(hypothesis, reference)
        assert counts["n_err"] == 0
        assert counts["wer"] == 0
        assert counts["n_ref"] == len(normalize_openlong_for_wer(hypothesis, reference)[1].split())
    assert measure_openlong_wer("cashflow wrong", "cash flow right")["n_err"] == 1


def test_empty_reference_keeps_upstream_reference_count():
    assert measure_openlong_wer("", "")["n_ref"] == 0
    assert measure_openlong_wer("word", "")["n_err"] == 1


@pytest.mark.parametrize(
    "validation,language,source,upstream",
    [
        (True, "English", "earnings21", True),
        (False, "English", "earnings21", False),
        (True, "Portuguese", "earnings21", False),
        (True, "English", "other", False),
    ],
)
def test_validation_only_dispatch(monkeypatch, validation, language, source, upstream):
    from recipe.phimm.agentic import scoring

    config = {"rewards": {source: {"path": "test_module", "name": "score"}}}
    row = {"data_source": source, "reward_model": {"ground_truth": "okay"}, "extra_info": {"language": language}}
    monkeypatch.setattr(scoring, "load_score_function", lambda *args: lambda **kwargs: {"legacy": True})
    result = score_response(config, row, "ok", validation=validation)
    assert (result.get("n_err") == 0) == upstream
    assert bool(result.get("legacy")) != upstream


def test_legacy_normalizer_and_reward_are_not_replaced():
    from recipe.phimm.reward.asr_metrics import normalize_text

    assert normalize_text("ahem", name="openasr_en") == "ahem"
    assert normalize_openlong_for_wer("ahem", "")[0] == ""
    assert measure_wer("cashflow wrong", "cash flow right")["n_err"] == 3
    assert measure_openlong_wer("cashflow wrong", "cash flow right")["n_err"] == 1


def test_real_validation_dispatch_and_training_reward_keep_different_normalizers():
    config = {"rewards": {"earnings21": {"path": "recipe/phimm/reward/asr_eval.py", "name": "openasr_en_eval"}}}
    row = {
        "data_source": "earnings21",
        "reward_model": {"ground_truth": "hello"},
        "extra_info": {"language": "English"},
    }
    assert score_response(config, row, ["ahem", "hello"])["n_err"] == 1
    assert score_response(config, row, ["ahem", "hello"], validation=True)["n_err"] == 0


def test_sft_audit_explicitly_selects_validation_scoring(monkeypatch):
    from recipe.phimm.agentic import scoring
    from recipe.phimm.sft.full_eval_audit import rescore

    calls = []
    monkeypatch.setattr(scoring, "score_response", lambda *args, **kwargs: calls.append(kwargs))
    rescore({}, "earnings21", {"gts": "reference"}, ["response"])
    assert calls == [{"validation": True}]


def coraal_rows():
    return {
        "n_err": [1] + [0] * 7,
        "n_ref": [1] + [100] * 7,
        "asr_detail": [json.dumps({"extra_info": {"id": f"coraal_{subset}_test-file"}}) for subset in CORAAL_SUBSETS],
    }


def test_coraal_macro_and_openlong_mean_preserve_pooled():
    rows = coraal_rows()
    rows["n_err"] += [1, 2]
    rows["n_ref"] += [10, 10]
    rows["asr_detail"] += [None, None]
    metrics = aggregate_error_rates(["coraal"] * 8 + ["earnings21", "earnings22"], rows)
    assert metrics["val-core/coraal/p_err/mean@1"] == 1 / 8
    assert metrics["val-aux/coraal/pooled_p_err/mean@1"] == 1 / 701
    assert metrics["val-core/openlong/p_err/mean@1"] == pytest.approx((0.1 + 0.2 + 1 / 8) / 3)
    assert metrics["val-aux/openlong/pooled_coraal_p_err/mean@1"] == pytest.approx((0.1 + 0.2 + 1 / 701) / 3)


def test_incomplete_or_unknown_coraal_cannot_be_an_official_mean():
    rows = coraal_rows()
    with pytest.raises(ValueError, match="all eight subsets"):
        aggregate_error_rates(["coraal"] * 7, {key: values[:7] for key, values in rows.items()})
    rows["asr_detail"][0] = json.dumps({"extra_info": {"id": "coraal_UNKNOWN_test-file"}})
    with pytest.raises(ValueError, match="known subset"):
        aggregate_error_rates(["coraal"] * 8, rows)
