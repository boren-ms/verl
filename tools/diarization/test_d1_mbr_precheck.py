"""MBR 的方向性、权重、并列和缺失伪参考计数检查。"""

import numpy as np
import pytest
from d1_mbr_precheck import choose_mbr, evaluation_vector


def test_empty_reference_does_not_invent_zero_counts():
    assert evaluation_vector({"empty_reference": True, "der": None, "text": None}, None) is None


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
