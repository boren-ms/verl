"""MBR 的方向性、权重、并列和缺失伪参考计数检查。"""

import numpy as np
import pytest
from d1_mbr_precheck import choose_mbr, evaluation_vector, failed_selection, selection_coverage


def test_empty_reference_failure_still_invalidates_selection_coverage():
    scored = {"id": "scored", "empty_reference": False}
    failed = {"id": "empty-failure", "empty_reference": True, "selection_failed": "no_valid_candidates_in_prefix"}
    evaluated, coverage = selection_coverage([scored, failed])
    assert evaluated == [scored]
    assert coverage == {
        "full_coverage_evaluable": False,
        "selection_windows": 2,
        "successful_selection_windows": 1,
        "expected_windows": 1,
        "evaluated_windows": 1,
        "missing_windows": ["empty-failure"],
    }


def test_empty_reference_does_not_invent_zero_counts():
    assert evaluation_vector({"empty_reference": True, "der": None, "text": None}, None) is None


@pytest.mark.parametrize("variant", ["MBR-DER", "MBR-joint", "oracle-DER", "oracle-joint"])
def test_no_valid_prefix_is_missing_even_when_greedy_is_invalid(variant):
    from types import SimpleNamespace

    greedy = {"id": "window", "source": "ami_train", "session": "session", "empty_reference": False, "valid": False}
    frozen = SimpleNamespace(vector=lambda record: np.array([4.0, 10.0, 2.0, 10.0]))
    result = failed_selection(greedy, 1.2, 4, variant, frozen)
    assert result["candidate"] is None and result["selected_vector"] is None
    assert result["valid_candidates"] == 0 and result["selection_failed"] == "no_valid_candidates_in_prefix"
    assert result["greedy_vector"] == [4.0, 10.0, 2.0, 10.0]


def test_columns_are_hypotheses():
    der = [[0, 0.1, 0.2], [0.9, 0, 0.3], [0.8, 0.2, 0]]
    selected, risk = choose_mbr(der, der)
    assert selected == 1
    assert np.allclose(risk, [0.85, 0.15, 0.25])


def test_joint_is_equal_weight_of_rates_not_ranks():
    der = [[0, 0.1, 0.2], [0.9, 0, 0.3], [0.8, 0.2, 0]]
    text = [[0, 1, 0.01], [0.1, 0, 0.01], [0.1, 1, 0]]
    assert choose_mbr(der, text)[0] == 1
    selected, risk = choose_mbr(der, text, joint=True)
    assert selected == 2
    assert np.allclose(risk, [0.475, 0.575, 0.13])


def test_ties_keep_original_candidate_order():
    assert choose_mbr(np.zeros((3, 3)), np.zeros((3, 3)))[0] == 0


def test_single_candidate():
    assert choose_mbr([[0]], [[0]]) == (0, [0.0])


def test_undefined_pseudo_reference_is_not_reference_leakage():
    matrix = [[0, float("nan"), float("nan")], [1, 0, 0.2], [1, 0.4, 0]]
    selected, risk = choose_mbr(matrix, matrix)
    assert selected == 2
    assert np.allclose(risk, [1, 0.4, 0.2])


def test_all_empty_is_explicit_tie():
    matrix = [[0, float("nan")], [float("nan"), 0]]
    assert choose_mbr(matrix, matrix) == (0, [0.0, 0.0])


@pytest.mark.parametrize("der,text", [([], []), ([[0, 1]], [[0, 1]]), ([[0]], [[0, 1], [1, 0]])])
def test_malformed_matrices_fail(der, text):
    with pytest.raises(AssertionError):
        choose_mbr(der, text)
