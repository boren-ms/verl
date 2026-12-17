"""Explicit old/new fixed-material gate regression tests."""

import copy
import math

import pytest

from recipe.phimm.tools.urgent24_seed_variability_report import markdown, variability_report


@pytest.fixture
def comparison():
    variants = {
        f"{era}{seed}": {"count": 1000, "B": value}
        for era in ("old", "new")
        for seed, value in enumerate((0.08, 0.1, 0.12))
    }
    return {
        "groups": [
            {"group": group, "count": 1000, "A_mean": 0.1, "A_runs": [0.1] * 3, "variants": copy.deepcopy(variants)}
            for group in ("overall", "rir/present")
        ]
    }


def report(comparison):
    return variability_report(comparison, [f"old{seed}" for seed in range(3)], [f"new{seed}" for seed in range(3)])


def test_overall_remains_two_percent_despite_large_seed_variance(comparison):
    result = report(comparison)
    assert result["groups"][0]["new_threshold"] == 0.02
    assert result["groups"][1]["new_threshold"] == pytest.approx(2 * math.sqrt(0.08 / 3))
    assert result["passed"] == {"new0": False, "new1": True, "new2": False}
    assert not result["complete"]
    assert "1 − B/A" in markdown(result)


def test_old_and_new_thresholds_are_independent(comparison):
    for row in comparison["groups"]:
        for seed in range(3):
            row["variants"][f"new{seed}"]["B"] = 0.103
    row = report(comparison)["groups"][1]
    assert row["new_threshold"] == 0.02
    assert row["variants"]["new0"]["old_pass"]
    assert not row["variants"]["new0"]["new_pass"]


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), -0.1])
def test_invalid_seed_wer_fails_closed(comparison, value):
    comparison["groups"][0]["variants"]["new0"]["B"] = value
    with pytest.raises(ValueError):
        report(comparison)


def test_missing_seed_fails_closed(comparison):
    del comparison["groups"][1]["variants"]["old2"]
    with pytest.raises(ValueError):
        report(comparison)


def test_small_group_is_display_only(comparison):
    row = comparison["groups"][1]
    row["count"] = 29
    for sample in row["variants"].values():
        sample["count"] = 29
    result = report(comparison)
    assert not result["groups"][1]["hard_gate"]
    assert "仅展示" in markdown(result)


def test_missing_overall_fails_closed(comparison):
    comparison["groups"] = comparison["groups"][1:]
    with pytest.raises(ValueError):
        report(comparison)


def test_zero_baseline_small_group_is_undefined_display_only(comparison):
    row = comparison["groups"][1]
    row.update(count=1, A_mean=0.0, A_runs=[0.0] * 3)
    for sample in row["variants"].values():
        sample["count"] = 1
    result = report(comparison)
    assert result["groups"][1]["new_std_B_over_A"] is None
    assert result["groups"][1]["variants"]["new0"]["new_pass"] is None
    assert "未定义" in markdown(result)


def test_zero_baseline_hard_group_still_fails_closed(comparison):
    comparison["groups"][0]["A_mean"] = 0.0
    with pytest.raises(ValueError):
        report(comparison)
