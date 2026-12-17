"""防止用逐句平均WER或非配对分母改变退化判定。"""

import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("ls_urgent_report", Path(__file__).with_name("report.py"))
REPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPORT)


def test_werr_uses_paired_corpus_counts_and_clean_run_mean():
    first = {"a": {"n_err": 1, "n_ref": 1, "gts": "a"}, "b": {"n_err": 0, "n_ref": 99, "gts": "b"}}
    second = {"a": {"n_err": 1, "n_ref": 1, "gts": "a"}, "b": {"n_err": 2, "n_ref": 99, "gts": "b"}}
    noisy = {"a": {"n_err": 1, "n_ref": 1, "gts": "a"}, "b": {"n_err": 5, "n_ref": 99, "gts": "b"}}
    result = REPORT.compare([first, second], [noisy], ["a", "b"])
    assert result["A_clean"] == pytest.approx(0.02)
    assert result["B_noisy"] == pytest.approx(0.06)
    assert result["WERR"] == pytest.approx(-2.0)
    assert REPORT.compare([first], [noisy], ["a"])["WERR"] == 0
    noisy["b"]["gts"] = "different"
    with pytest.raises(ValueError, match="配对"):
        REPORT.compare([first], [noisy], ["a", "b"])


def test_zero_clean_wer_is_undefined():
    clean = {"a": {"n_err": 0, "n_ref": 4, "gts": "a"}}
    noisy = {"a": {"n_err": 2, "n_ref": 4, "gts": "a"}}
    assert REPORT.compare([clean], [noisy], ["a"])["WERR"] is None
