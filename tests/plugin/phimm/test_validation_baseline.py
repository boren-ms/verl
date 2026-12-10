"""Baseline reductions use corpus rates and each metric's complete official suite."""

from pathlib import Path

import pytest
import yaml

from recipe.phimm.agentic.scoring import aggregate_error_rates, baseline_error_rates


def baseline():
    root = Path(__file__).resolve().parents[3]
    path = root / "plugins/phimm/src/recipe/phimm/config/validation_baseline/enus_dtest_display.yaml"
    return yaml.safe_load(path.read_text())


def test_official_suites_and_baseline_means():
    config = baseline()
    assert set(config["suites"]["enus_ter5"]["rates"]) == {
        "conversation",
        "meetings",
        "product",
        "shiproom",
        "dictation",
    }
    assert set(config["suites"]["enus_eer5"]["rates"]) == {"banking", "medical", "meetings", "product", "shiproom"}
    metrics = {}
    for spec in config["suites"].values():
        for source, rate in spec["rates"].items():
            metrics[f"val-core/{source}/{spec['metric']}/mean@1"] = rate * 0.8
    result = baseline_error_rates(metrics, config)
    for suite, metric, expected in (
        ("enus_ter5", "dter_p_err", 0.1725067773682351),
        ("enus_eer5", "eer_p_err", 0.2319470836553162),
    ):
        assert result[f"val-baseline/{suite}/{metric}/mean@1"] == pytest.approx(expected)
        assert result[f"val-core/{suite}/{metric}/mean@1"] == pytest.approx(expected * 0.8)
        assert result[f"val-core/{suite}/{metric}_rr/mean@1"] == pytest.approx(0.2)


def test_corpus_then_equal_dataset_mean_and_suite_reduction():
    config = {"suites": {"test": {"metric": "dter_p_err", "rates": {"a": 0.2, "b": 0.4}}}}
    metrics = aggregate_error_rates(["a", "a", "b"], {"dter_n_err": [1, 0, 40], "dter_n_ref": [1, 9, 100]})
    result = baseline_error_rates(metrics, config)
    # Dataset A is 1/10, not the mean of 1/1 and 0/9; suite is (.1+.4)/2.
    assert result["val-core/test/dter_p_err/mean@1"] == pytest.approx(0.25)
    # RR uses suite means, not the mean of the per-dataset reductions (.5, 0).
    assert result["val-core/test/dter_p_err_rr/mean@1"] == pytest.approx(1 / 6)


@pytest.mark.parametrize("value", [None, float("nan"), float("inf")])
def test_missing_or_nonfinite_dataset_does_not_publish_partial_suite(value):
    config = {"suites": {"test": {"metric": "eer_p_err", "rates": {"a": 0.2, "b": 0.8}}}}
    metrics = {"val-core/a/eer_p_err/mean@1": 0.1, "val-core/b/eer_p_err/mean@1": value}
    result = baseline_error_rates(metrics, config)
    assert "val-core/test/eer_p_err/mean@1" not in result
    assert "val-core/test/eer_p_err_rr/mean@1" not in result


def test_zero_baseline_has_rate_but_no_undefined_reduction():
    config = {"suites": {"test": {"metric": "eer_p_err", "rates": {"a": 0.0}}}}
    result = baseline_error_rates({"val-core/a/eer_p_err/mean@1": 0.1}, config)
    assert result["val-core/test/eer_p_err/mean@1"] == 0.1
    assert not any("_rr/" in key for key in result)
    assert baseline_error_rates({}, None) == {}
