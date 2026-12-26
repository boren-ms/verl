"""P5a 的并列、无效项和“先选八项、再过九项”保留门槛。"""

import copy
import importlib.util
import os

import numpy as np
import pytest
from d2_select import choose, p5a


def infos():
    values = [
        {
            "ref_s": 100,
            "miss_s": 20 - i,
            "fa_s": 0,
            "conf_s": 0,
            "rank_text_err": 30 - i,
            "rank_text_len": 100,
            "rank_greedy_text_err": 30,
            "rank_greedy_text_len": 100,
            "greedy_invalid": 0,
            "invalid": 0,
        }
        for i in range(9)
    ]
    return values


def test_strict_joint_improvement_is_retained():
    best, keep, reward8, reward9 = choose(infos())
    assert (best, keep) == (8, True)
    assert reward8[-1] == reward9[-1] == 1


def test_ties_do_not_count_as_better_than_greedy():
    values = [copy.deepcopy(infos()[0]) for _ in range(9)]
    best, keep, _, _ = choose(values)
    assert best == 1 and not keep


def test_invalid_zero_reward_cannot_beat_negative_valid_reward():
    values = infos()
    values[-1]["invalid"] = 1
    best, _, _, _ = choose(values)
    assert best == 7


def test_invalid_greedy_and_empty_reference_are_dropped():
    values = infos()
    for info in values:
        info["greedy_invalid"] = 1
    assert choose(values)[:2] == (None, False)
    for info in values:
        info["greedy_invalid"] = 0
        info["ref_s"] = 0
    assert choose(values)[:2] == (None, False)


def test_zero_greedy_text_errors_fail_as_in_r6():
    values = infos()
    for info in values:
        info["rank_greedy_text_err"] = 0
    with pytest.raises(ValueError):
        choose(values)


def test_randomized_parity_with_frozen_r6():
    filename = os.environ.get("R6_RANK_REFERENCE")
    if not filename:
        pytest.skip("Set R6_RANK_REFERENCE to the byte-pinned R6 rl_rank.py")
    spec = importlib.util.spec_from_file_location("frozen_r6_rank", filename)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    rng = np.random.default_rng(20261222)
    for _ in range(500):
        values = infos()
        for info in values:
            info.update(
                miss_s=int(rng.integers(10)), rank_text_err=int(rng.integers(10)), invalid=int(rng.random() < 0.1)
            )
        for group in (values[1:], values):
            np.testing.assert_array_equal(
                p5a(group), reference.group_rank_rewards(["window"] * len(group), group, "P5a")
            )
